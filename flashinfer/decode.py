"""
Copyright (c) 2023-2026 by FlashInfer team.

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
import math
import numbers
import os
import warnings
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, overload

import torch

from .api_logging import flashinfer_api, flashinfer_experimental_api
from .trace.templates.attention import (
    gqa_paged_decode_trace,
    gqa_paged_decode_plan_trace,
    single_decode_with_kv_cache_trace,
    trtllm_batch_decode_trace_dispatch,
    xqa_batch_decode_trace,
)

## NOTE: MLA functions have been moved to mla.py, but we keep the aliases here for backward compatibility.
from .mla import (
    trtllm_batch_decode_sparse_mla_dsv4 as trtllm_batch_decode_sparse_mla_dsv4,
    trtllm_batch_decode_with_kv_cache_mla as trtllm_batch_decode_with_kv_cache_mla,
    xqa_batch_decode_with_kv_cache_mla as xqa_batch_decode_with_kv_cache_mla,
)
from .xqa import xqa, xqa_mla as xqa_mla
from .cudnn import cudnn_batch_decode_with_kv_cache as cudnn_batch_decode_with_kv_cache
from .cudnn.decode import CUDNN_AVAILABLE as _CUDNN_GRAPH_AVAILABLE
from .cudnn.utils import (
    cudnn_frontend_frost_runtime_available,
    cudnn_frontend_serves_frost_decode,
)
from .cudnn.decode import CudnnDecodeGraph, prepare_cudnn_batch_decode
from .jit import (
    gen_batch_decode_module,
    gen_customize_batch_decode_module,
    gen_customize_batch_prefill_module,
    gen_single_decode_module,
    get_batch_decode_uri,
    get_batch_prefill_uri,
    get_single_decode_uri,
    setup_cubin_loader,
    gen_trtllm_gen_fmha_module,
)
from .page import get_seq_lens
from .prefill import (
    _nvfp4_kv_requires_disabled_split_kv,
    get_batch_prefill_jit_module,
    get_batch_prefill_module,
    get_single_prefill_module,
)
from .utils import (
    log2e,
    FP4Tensor,
    MaskMode,
    PosEncodingMode,
    TensorLayout,
    _check_block_tables_shape,
    _check_cached_qkv_data_type,
    _check_kv_layout,
    _check_pos_encoding_mode,
    _check_trtllm_gen_fmha_io,
    _check_workspace_buffer_alignment,
    check_shape_dtype_device,
    check_has_sinks_undeclared,
    get_alibi_slopes,
    _get_cache_alibi_slopes_buf,
    _get_trtllm_gen_multi_ctas_kv_counter_buffer,
    _get_trtllm_gen_workspace_counter_buffer,
    _resolve_trtllm_gen_multi_ctas_kv_counter_buffer,
    get_trtllm_gen_multi_ctas_kv_counter_bytes,
    _get_range_buf,
    _unpack_paged_kv_cache,
    canonicalize_torch_dtype,
    determine_attention_backend,
    device_support_pdl,
    get_device_sm_count,
    is_float8,
    register_custom_op,
    register_fake_op,
    ceil_div,
    round_up,
    get_compute_capability,
    SINGLE_KERNEL_TMP_SIZE,
    prepare_jit_additional_args,
)


_BATCH_DECODE_PLAN_LEGACY_POS_ARGS = (
    "pos_encoding_mode",
    "window_left",
    "logits_soft_cap",
    "q_data_type",
    "kv_data_type",
    "o_data_type",
    "data_type",
    "sm_scale",
    "rope_scale",
    "rope_theta",
    "non_blocking",
    "block_tables",
    "seq_lens",
    "fixed_split_size",
    "disable_split_kv",
    "q_len_per_req",
)


def _check_split_kv_headroom(split_kv_headroom: Any, wrapper: Any) -> int:
    """Refuse a ``split_kv_headroom`` of the wrong type or range, or under ``batch_invariant=True``; return it as an int.

    CUDA-core decode, whose own split planner (DecodePlan) does not take the headroom, and head dims the split-KV merge
    kernel lacks are refused where each entry point checks ``disable_split_kv``, once the plan's kernel path is known
    (``use_token_head_sf`` moves a plan to tensor cores; cuDNN ignores the headroom).
    """
    if isinstance(split_kv_headroom, bool) or not isinstance(
        split_kv_headroom, numbers.Integral
    ):
        raise TypeError(
            f"split_kv_headroom must be an int, got {type(split_kv_headroom).__name__}"
        )
    split_kv_headroom = int(split_kv_headroom)
    # The planner keeps the raised budget in 32 bits; a larger value would wrap around.
    if not 0 <= split_kv_headroom < 2**31:
        raise ValueError(
            f"split_kv_headroom must be in [0, 2**31), got {split_kv_headroom}"
        )
    if split_kv_headroom and getattr(wrapper, "_batch_invariant", None) is not None:
        raise ValueError(
            "split_kv_headroom changes how the KV is split and is not available with batch_invariant=True"
        )
    return split_kv_headroom


_SPLIT_KV_HEADROOM_CUDA_CORE = (
    "split_kv_headroom is not supported by CUDA-core decode; "
    "use use_tensor_cores=True with backend='fa2'."
)

# A split plan of the fa2 planner ends in VariableLengthMergeStates (VariableLengthAttentionSum for variants without
# softmax) in include/flashinfer/attention/cascade.cuh, which dispatch on DISPATCH_HEAD_DIM (include/flashinfer/utils.cuh)
# and raise "Unsupported head_dim" for any other head dim. plan() resolves backend="auto" to fa2 for all of those (fa3
# only takes 64, 128 and 256), so the refusal below can key on the requested backend.
_SPLIT_KV_MERGE_HEAD_DIMS = (64, 128, 256, 512)


def _split_kv_headroom_frozen_error(frozen: int, got: int) -> str:
    return (
        "split_kv_headroom is part of the frozen cudagraph shape: this wrapper was planned with a "
        f"headroom of {frozen}, this plan has {got} (the headroom is 0 when disable_split_kv is True or "
        "fixed_split_size > 0). Keep split_kv_headroom, disable_split_kv and fixed_split_size the same for "
        "every plan of a CUDA graph, or use a separate wrapper."
    )


def _split_kv_headroom_head_dim_error(head_dim: int) -> str:
    return (
        f"split_kv_headroom is not supported for head_dim={head_dim}: it makes the fa2 planner split the KV, and "
        f"the kernel that merges the split chunks only has head_dim in {_SPLIT_KV_MERGE_HEAD_DIMS}."
    )


def _frozen_split_kv_headroom(
    split_kv_headroom: int, disable_split_kv: bool, fixed_split_size: Optional[int]
) -> int:
    """The headroom a CUDA-graph wrapper freezes: the one the planner takes, ``0`` when ``disable_split_kv`` or a
    positive ``fixed_split_size`` turns it off. Changing it between plans of a graph changes the grid, the workspace
    layout and whether the merge kernel runs, which a captured graph cannot follow."""
    if fixed_split_size is not None:
        # The planner reads it as int32 (csrc/batch_prefill.cu narrows the binding's int64): judge it the same way.
        fixed_split_size = (int(fixed_split_size) + 2**31) % 2**32 - 2**31
    if disable_split_kv or (fixed_split_size is not None and fixed_split_size > 0):
        return 0
    return split_kv_headroom


def _split_kv_headroom_for_fa2_plan(
    split_kv_headroom: int, kv_data_type: torch.dtype, device: torch.device
) -> int:
    """The headroom the fa2 planner gets: 0 for an NVFP4 KV cache on the archs where the prefill wrappers disable
    split-KV of NVFP4 (_nvfp4_kv_requires_disabled_split_kv), so that it never widens the split there."""
    if split_kv_headroom and _nvfp4_kv_requires_disabled_split_kv(kv_data_type, device):
        return 0
    return split_kv_headroom


def _merge_deprecated_plan_kwargs(
    api_name: str,
    deprecated_positional_args: Tuple[Any, ...],
    legacy_positional_names: Tuple[str, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    if len(deprecated_positional_args) > len(legacy_positional_names):
        raise TypeError(
            f"{api_name}.plan() accepts at most {len(legacy_positional_names)} "
            "deprecated optional positional arguments after page_size; got "
            f"{len(deprecated_positional_args)}"
        )

    merged_kwargs = dict(kwargs)
    for name, value in zip(
        legacy_positional_names, deprecated_positional_args, strict=False
    ):
        if name in merged_kwargs:
            raise TypeError(
                f"{api_name}.plan() got multiple values for argument {name!r}"
            )
        merged_kwargs[name] = value
    return merged_kwargs


def _warn_deprecated_plan_positional_args(api_name: str) -> None:
    warnings.warn(
        f"Passing optional arguments to {api_name}.plan() positionally is "
        "deprecated; pass them as keyword arguments instead. Scheduled for "
        "removal in a future release.",
        DeprecationWarning,
        stacklevel=3,
    )


_PRIMS_TS_Q_TOKEN_KV_BLOCK_SPARSE_LAZY_EXPORTS = frozenset(
    {
        "QTokenKvBlockSparsePagedTSWrapper",
        "get_q_token_kv_block_sparse_max_workspace_size",
        "get_q_token_kv_block_sparse_workspace_size",
        "q_token_kv_block_sparse_attention_with_paged_kv_cache",
    }
)
_PRIMS_TS_LAZY_EXPORTS = (
    frozenset(
        {
            "PrimsTSBatchDecodePlan",
            "get_prims_ts_batch_decode_max_workspace_size",
            "get_prims_ts_batch_decode_workspace_size",
            "make_q_token_kv_block_sparse_qo_indptr",
            "prepare_prims_ts_batch_decode_with_kv_cache",
            "suggest_q_token_kv_block_sparse_group_size",
            "validate_q_token_kv_block_sparse_group_size",
        }
    )
    | _PRIMS_TS_Q_TOKEN_KV_BLOCK_SPARSE_LAZY_EXPORTS
)


def __getattr__(name: str):
    """Resolve PrimTS decode APIs without loading their runtime at import."""

    if name in _PRIMS_TS_LAZY_EXPORTS:
        if name in _PRIMS_TS_Q_TOKEN_KV_BLOCK_SPARSE_LAZY_EXPORTS:
            from .attention.prims_ts.variants import q_token_kv_block_sparse_metadata

            value = getattr(q_token_kv_block_sparse_metadata, name)
        else:
            from .attention.prims_ts.variants import decode

            value = getattr(decode, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _PRIMS_TS_LAZY_EXPORTS)


@flashinfer_experimental_api(feature="SM110 GQA decode")
def sm110_gqa_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    q_scale: float = 1.0,
) -> torch.Tensor:
    r"""Decode one token with the exact-SM110 FP16 GQA specialization.

    Parameters
    ----------
    q : torch.Tensor
        Contiguous FP16 query tensor with shape ``[batch, 32, 128]``.
    kv : torch.Tensor
        Contiguous FP16 stacked KV tensor with shape
        ``[batch, 2, 8, capacity, 128]``. Index 0 contains K and index 1
        contains V.
    sequence_lengths : torch.Tensor
        Contiguous CUDA int32 tensor with shape ``[batch]``. Each entry selects
        the valid KV prefix for that request and must be in ``[1, capacity]``.
    out : Optional[torch.Tensor]
        Optional caller-owned contiguous FP16 output with the same shape and
        device as ``q``. It must not alias ``q``.
    q_scale : float
        Additional query scale applied before the standard ``1 / sqrt(128)``
        attention scale.

    Returns
    -------
    torch.Tensor
        The decoded output in ``out`` when supplied, otherwise a newly
        allocated tensor.
    """

    from .experimental.sm110_gqa_decode.backend import sm110_gqa_decode as decode

    return decode(
        q,
        kv,
        sequence_lengths,
        out=out,
        q_scale=q_scale,
    )


@flashinfer_experimental_api(feature="Prepared SM110 GQA decode")
def prepare_sm110_gqa_decode(
    inputs: dict[str, Any], num_splits: Optional[int] = None
) -> dict[str, Any]:
    r"""Prepare repeated FP16 GQA decode launches on an exact SM110 GPU.

    Parameters
    ----------
    inputs : dict[str, Any]
        Contiguous CUDA tensors ``Q`` [B,32,128], ``KV`` [B,2,8,capacity,128],
        caller-owned ``O`` [B,32,128] (all FP16), and int32
        ``sequence_lengths`` [B]. All tensors must share one CUDA device and
        ``O`` must not alias any input storage. Optional ``q_scale`` defaults
        to 1.0 and must be finite and positive.
    num_splits : Optional[int]
        ``None`` (or ``1``) selects the size-based route with one split: one
        request over a 64-key cache uses the short kernel and over 65..128 keys
        the long kernel; one request over 129..256 keys or two requests over at
        most 512 keys use the one-split 64-token-tile build of the split-KV
        kernel, one or two requests over longer caches its four-slot-ring
        64-token-tile build, and three or more requests its one-split
        32-token-tile build. An explicit count in ``{2, 4, 8, 10, 16}``
        launches the run-time-split program of the shape's tile (64-token tiles
        for one or two requests over at most 4095 keys, 32-token tiles
        otherwise) with that many splits; any other value is rejected.

    Returns
    -------
    dict[str, Any]
        Opaque prepared state owning tensor references and any workspace.
        Pass it to :func:`launch_sm110_gqa_decode_prepared` without modifying it.

    Notes
    -----
    This opt-in interface separates allocation and JIT compilation from
    sustained decode. The route is a pure function of the batch, the cache
    capacity and ``num_splits``; a split route owns FP32 partial buffers and
    self-resetting completion counters in the prepared state.
    Every sequence length must remain in ``[1, capacity]`` at every launch.
    GPU length values may change between launches; preparation does not read
    them back to the host. The caller is responsible for this precondition.
    Prepare and warm up before CUDA Graph capture. Retain the prepared state
    until all asynchronous work completes and captured Graphs are retired.
    """
    from .experimental.sm110_gqa_decode.backend import prepare_for_launch

    return prepare_for_launch(inputs, num_splits=num_splits)


@flashinfer_experimental_api(feature="Balanced paged GQA decode")
def prepare_balanced_batch_decode_with_kv_cache(
    query: torch.Tensor,
    kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    q_len_per_req: int = 1,
    out: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
    backend: str = "cake",
):
    r"""Prepare on-device load-balanced BF16 paged GQA decode (SM100/SM103).

    The experimental Cake backend serves ragged paged decode batches with one
    persistent launch whose work plan is derived on the GPU from ``seq_lens``:
    long requests are split across CTAs and short ones packed, with no host
    planning, no request permutation and no per-length CUDA Graph variants
    (the kernel-owned scheduler requested in flashinfer-ai/flashinfer#4832).

    Parameters
    ----------
    query : torch.Tensor
        BF16 ``[batch * q_len_per_req, num_q_heads, 128]``; request ``b`` owns
        rows ``[b * q_len_per_req, (b + 1) * q_len_per_req)`` and query head
        ``h`` attends to KV head ``h // 8`` (exactly eight query heads per KV
        head).
    kv_cache : Tuple[torch.Tensor, torch.Tensor]
        ``(k_cache, v_cache)``, each BF16 ``[num_pages, num_kv_heads, 16, 128]``
        (``HND`` pages of 16 tokens).
    block_tables : torch.Tensor
        int32 ``[batch, max_pages]`` page ids per request.  A width that is a
        multiple of eight pages is read in place; other widths are copied
        into a padded table inside ``workspace_buffer`` at preparation.
    seq_lens : torch.Tensor
        int32 ``[batch]`` KV lengths including the ``q_len_per_req`` new
        tokens.  Read on device at every launch.
    workspace_buffer : torch.Tensor
        Caller-owned CUDA bytes of at least
        :func:`flashinfer.experimental.balanced_gqa_decode.cake_backend.balanced_gqa_decode_workspace_size`;
        the split partials and the kernel's self-resetting counters live here,
        so the region must not be shared with other work between launches.
    sm_scale : Optional[float]
        Softmax scale; defaults to ``1 / sqrt(128)``.
    q_len_per_req : int
        Query tokens per request (speculative / MTP verify).  Row ``j`` of a
        request attends causally to its first ``seq_len - (q_len_per_req - 1 - j)``
        KV positions.
    out : Optional[torch.Tensor]
        Optional caller-owned BF16 ``[batch * q_len_per_req, num_q_heads, 128]``.
    kv_layout : str
        Only ``"HND"`` is supported.
    backend : str
        Only ``"cake"`` is supported.

    Returns
    -------
    BalancedGQADecodeRunner
        Calling it launches the decode on the current stream with no CUDA
        allocation or host synchronization and returns ``out``.  CUDA Graph
        capture belongs to the caller; a captured runner replays correctly
        for any lengths later written into ``seq_lens``.  See
        ``flashinfer/experimental/balanced_gqa_decode/README.md``.
    """
    if backend != "cake":
        raise ValueError("balanced GQA decode currently supports backend='cake'")
    from .experimental.balanced_gqa_decode.cake_backend import (
        prepare_balanced_batch_decode_with_kv_cache as prepare,
    )

    return prepare(
        query,
        kv_cache,
        block_tables,
        seq_lens,
        workspace_buffer,
        sm_scale=sm_scale,
        q_len_per_req=q_len_per_req,
        out=out,
        kv_layout=kv_layout,
        backend="cake",
    )


@flashinfer_experimental_api(feature="Prepared SM110 GQA decode launch")
def launch_sm110_gqa_decode_prepared(prepared: dict[str, Any]) -> torch.Tensor:
    r"""Launch prepared decode on the current PyTorch stream and return its O.

    ``prepared`` is the unmodified result of :func:`prepare_sm110_gqa_decode`.
    Its tensors and workspace must remain alive through asynchronous launches
    and CUDA Graph replays. GPU sequence lengths may change within the valid
    range, while shapes, storage, and query scale remain fixed.

    Concurrent invocations require independent prepared objects and output/
    workspace storage. A prepared object can be reused on ordered streams,
    including event-ordered stream handoffs. No allocations or host reads of
    sequence lengths occur in this launch path.
    """
    from .experimental.sm110_gqa_decode.backend import launch_prepared

    return launch_prepared(prepared)


@functools.cache
def get_single_decode_module(*args):
    uri = get_single_decode_uri(*args)
    module = gen_single_decode_module(*args).build_and_load()
    run_func = module.run

    # torch library for single_decode_with_kv_cache

    @register_custom_op(f"flashinfer::{uri}_run", mutates_args=("tmp", "o"))
    def run_single_decode(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        tmp: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        run_func(
            q,
            k,
            v,
            tmp,
            o,
            maybe_lse,
            kv_layout_code,
            window_left,
            alibi_slopes,
            logits_soft_cap,
            sm_scale,
            1.0 / rope_scale,  # rope_rcp_scale
            1.0 / rope_theta,  # rope_rcp_theta
        )

    @register_fake_op(f"flashinfer::{uri}_run")
    def _fake_run_single_decode(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        tmp: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        pass

    # Register the module.
    return SimpleNamespace(run=run_single_decode)


@functools.cache
def get_batch_decode_jit_module(module_name: str, jit_module: Any):
    plan_func = jit_module.plan
    workspace_size_func = getattr(jit_module, "workspace_size", None)
    run_func = jit_module.run

    @register_custom_op(
        f"flashinfer::{module_name}_run",
        mutates_args=(
            "float_workspace_buffer",
            "int_workspace_buffer",
            "paged_k_cache",
            "paged_v_cache",
            "o",
            "maybe_lse",
        ),
    )
    def run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: List[int],
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        *args,
    ) -> None:
        run_func(
            float_workspace_buffer,
            int_workspace_buffer,
            plan_info_vec,
            q,
            paged_k_cache,
            paged_v_cache,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            o,
            maybe_lse,
            kv_layout_code,
            window_left,
            enable_pdl,
            *args,
        )

    @register_fake_op(f"flashinfer::{module_name}_run")
    def _fake_run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: List[int],
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        *args,
    ) -> None:
        pass

    return SimpleNamespace(
        plan=plan_func,
        workspace_size=workspace_size_func,
        run=run_batch_decode,
    )


@functools.cache
def get_batch_decode_module(*args):
    uri = get_batch_decode_uri(*args)
    mod = gen_batch_decode_module(*args).build_and_load()
    plan_func = mod.plan
    workspace_size_func = getattr(mod, "workspace_size", None)
    run_func = mod.run

    # torch library for batch_decode_with_paged_kv_cache_run

    @register_custom_op(
        f"flashinfer::{uri}_run",
        mutates_args=(
            "float_workspace_buffer",
            "int_workspace_buffer",
            "paged_k_cache",
            "paged_v_cache",
            "o",
            "maybe_lse",
        ),
    )
    def run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: List[int],
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        alibi_slopes: Optional[torch.Tensor],
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        run_func(
            float_workspace_buffer,
            int_workspace_buffer,
            plan_info_vec,
            q,
            paged_k_cache,
            paged_v_cache,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            o,
            maybe_lse,
            kv_layout_code,
            window_left,
            enable_pdl,
            alibi_slopes,
            logits_soft_cap,
            sm_scale,
            1.0 / rope_scale,  # rope_rcp_scale
            1.0 / rope_theta,  # rope_rcp_theta
        )

    @register_fake_op(f"flashinfer::{uri}_run")
    def _fake_run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: List[int],
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        alibi_slopes: Optional[torch.Tensor],
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        pass

    # Register the module.
    #
    # Note that plan is not part of model logic. It should not be included in
    # Cuda Graph or torch.compile. So, we don't provide a torch library for plan.
    return SimpleNamespace(
        plan=plan_func,
        workspace_size=workspace_size_func,
        run=run_batch_decode,
    )


@functools.cache
def get_trtllm_gen_fmha_module():
    mod = gen_trtllm_gen_fmha_module()
    op = mod.build_and_load()
    for library_path in mod.get_library_paths():
        setup_cubin_loader(library_path)
    return op


# Granularity (in tokens) at which the cudnn decode backend rounds up
# max_seq_len_kv / block-table width, so one built cuDNN graph serves many steps.
# 2048 is also where cudnn-frontend 1.30's placement starts ranking its FROST decode
# tile ahead of the backend's prefill-class engine for multi-token rows (that engine
# is ~8x slower than fa2 there); declaring at least that keeps short caches fast.
_CUDNN_DECODE_MAX_KV_BUCKET = 2048

# backend="auto" on the decode wrapper: "0" never resolves to cudnn, "1" applies
# the cudnn rule on an older cudnn-frontend too (benchmarking / bisection),
# unset applies the rule below on cudnn-frontend 1.30+.
_DECODE_AUTO_CUDNN_ENV = "FLASHINFER_DECODE_AUTO_CUDNN"


# The auto rule's envelope (B200 matrix in _auto_decode_prefers_cudnn): the FROST
# decode tile packs q_len_per_req * group query rows into one 128-row CTA per
# (batch, KV head) unit, and wins once it has at least 32 of them and at least
# 64 CTAs.
_AUTO_CUDNN_MIN_ROWS = 32
_AUTO_CUDNN_MAX_ROWS = 128
_AUTO_CUDNN_MIN_UNITS = 64

# Single-token d256 (B200 grids in _auto_decode_prefers_cudnn): cuDNN's d256
# decode tile runs one CTA per (batch, KV head) unit with the group's rows
# packed and does not split KV unless the frontend was told the graph is
# replayed under a CUDA graph. Its envelope is a band of units: below it the
# one-CTA-per-unit kernel idles most of the GPU while fa2 fills it, above
# about 1.7 waves the second wave's tail and fa2's own scheduling even out.
_AUTO_CUDNN_D256_MIN_UNITS = 96
_AUTO_CUDNN_D256_MIN_UNITS_REPLAY = 64
_AUTO_CUDNN_D256_MAX_UNITS = 256
_AUTO_CUDNN_D256_GROUPS = (4, 8, 16)

# Single-token d128 at pages of 2 / 4 keys (B200 / B300 grids in
# _auto_decode_prefers_cudnn): cuDNN beats fa2's tensor-core decode except in a
# band of (batch, KV head) units around one wave, where long caches lose.
# Page 1 stays on fa2: some backend decode engines return wrong output at a
# one-key page, and the first plan can be one of them until the frontend
# declines it.
_AUTO_CUDNN_SMALL_PAGES = (2, 4)
_AUTO_CUDNN_SMALL_PAGE_GROUPS = (4, 8)
_AUTO_CUDNN_SMALL_PAGE_UNIT_GAP = (64, 256)


def _auto_decode_prefers_cudnn(
    *,
    compute_capability: Tuple[int, int],
    frontend_serves_frost_decode: bool,
    cudnn_available: bool,
    q_data_type: torch.dtype,
    kv_data_type: torch.dtype,
    o_data_type: torch.dtype,
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    batch_size: int,
    page_size: int,
    pos_encoding_mode: str,
    window_left: int,
    logits_soft_cap: float,
    q_len_per_req: int,
    fa2_available: bool = True,
    frost_runtime_available: bool = True,
    fixed_split_size: Optional[int] = None,
    disable_split_kv: bool = False,
    replay_hint: bool = False,
    override: Optional[str] = None,
) -> bool:
    """Whether ``backend="auto"`` should run this decode plan on cuDNN.

    cuDNN takes multi-token decode rows (speculative / MTP verification,
    ``2 <= q_len_per_req <= 4``) of fp16 / bf16 head_dim-128 GQA models on
    SM100 / SM103 when cudnn-frontend's default SM100 engine serves them with
    its FROST decode tile and that tile has enough work: one 128-row CTA per
    (batch, KV head) unit packing the group's rows, so the envelope is
    ``q_len_per_req * group`` in [32, 128] rows per CTA and ``batch_size *
    num_kv_heads >= 64`` CTAs. Measured on B200 (cudnn-frontend 1.30.0 default
    placement, cuDNN 9.26, bf16, page 16, CUDA-graph replay, kernel time
    through the wrapper, cuDNN vs fa2's tensor-core decode, 1k / 4k / 16k
    caches): 64/4 two rows at b=32, 24 vs 50, 65 vs 139 and 480 vs 533 us;
    four rows, 24 vs 65, 65 vs 184 and 220 vs 529 us; 64/8 four rows at b=8,
    26 vs 29, 47 vs 69 and 217 vs 251 us; 64/4 two rows at b=128, 82 vs 126,
    482 vs 530 and 1878 vs 2046 us. Below the envelope the tile loses: 16 rows
    per CTA (64/8 at two rows) 1.0-1.7x at every batch from 8 and every cache,
    32 CTAs (64/4 at b=8) 1.2x at a 1k cache and a win only from 4k, b=1 about
    2x. Also outside: single-token decode (the frontend ranks its backend
    decode engine ahead of the tile there, and that engine's standing against
    fa2 is mixed: 64/4 at b=32 0.7-1.1x, at b=128 0.9-1.8x), a GQA group that
    does not divide 128 (96/8 packs 4 of 12 heads per row group: 1.1-1.9x),
    d64 / d256 (32/2 is 0.65-1.1x at b=32 and 1.2-3x below), a sliding window
    (the tile's window path is unmeasured), RoPE / soft-cap (the cudnn path
    does not apply them), and more than 128 rows per CTA, where cuDNN serves
    the graph with its prefill tile.

    Single-token decode of fp16 / bf16 head_dim-256 GQA models (groups 4, 8
    and 16, the rows the d256 decode tile packs into one CTA) also goes to
    cuDNN, in a band of ``batch_size * num_kv_heads`` units: 96 to 256 CTAs,
    and from 64 CTAs when ``replay_hint`` says the wrapper tells the frontend
    the graph is replayed under a CUDA graph (cudnn-frontend 1.31+), where
    the tile splits KV below one wave instead of leaving most SMs idle.
    Measured on B200 (148 SMs, clocks capped at 1155 MHz; cudnn-frontend
    develop at 1.31 with the hint, default placement; cuDNN 9.26; bf16, page
    16, CUDA-graph replay, kernel time, 1k / 4k / 16k caches; cuDNN vs fa2's
    tensor-core decode, whose CUDA-core kernel is 1.5-9x slower still): at
    128 CTAs 0.50-0.88x at 1k / 4k for 16/4, 32/4, 64/8, 8/1, 64/4 and 32/2,
    0.57-1.09x at 16k; at 96 CTAs 0.50-0.76x at 1k, 0.96-1.0x at 4k, 0.70-
    0.98x at 16k; at 148-256 CTAs 0.5-0.96x with a few parity cells at 16k.
    At 64 CTAs the unsplit tile loses at 4k (1.13-1.25x; 0.88-0.94x at 1k,
    0.64-0.96x at 16k) while the hinted split-2 plan wins everywhere (0.78-
    0.93x at 4k, 0.59-0.99x at 16k). Outside the band: 32 CTAs 1.1-1.85x
    unsplit and mixed (0.60-1.20x) with the hinted split-4 plan; 512 and
    1024 CTAs mixed (0.47-1.33x). Multi-token d256 rows ride cuDNN's prefill
    tile (the 32-row decode tile is not routed) and measure mixed, so they
    stay on fa2; groups of 1, 2 and 32 and the non-dividing groups are
    unmeasured or run the prefill tile and stay on fa2 as well.

    Single-token decode of bf16 head_dim-128 GQA models (groups 4 and
    8) at pages of 2 or 4 keys also goes to cuDNN, outside a band of
    ``batch_size * num_kv_heads`` units strictly between 64 and 256: fa2's
    page gather slows it there while cuDNN's decode engine holds its page-16
    speed. Measured on B200 (1000 W) and B300 (1100 W), cuDNN 9.27, bf16,
    CUDA-graph replay, kernel time, 32/8 and 64/8, pages 1 and 4, batch
    1-128, 2k / 8k / 32k caches, cuDNN vs fa2's tensor-core decode: 1.03-1.30x
    at 8-64 and 256-1024 units; at 128 units 1.12-1.19x with 2k caches but
    0.89-1.01x with 8k / 32k caches, so the band stays on fa2. Against the
    CUDA-core decode (``use_tensor_cores=False``) cuDNN is 1.4-5.4x faster in
    every measured cell. Page 2 was measured at one point (b16, 8k, 0.98x,
    inside the band). Multi-token rows, windows and other head dims and
    groups at these pages stay on fa2. Page 1 measured the same, but stays on
    fa2 until the installed frontend declines the backend decode plans that
    are wrong at one-key pages.

    ``fa2_available=False`` says the plan has no fa2 kernel at all (multi-token
    rows without tensor cores: the CUDA-core decode kernel is single-token);
    cudnn then takes every plan its decode path can run (fp16 / bf16 d128 /
    d256, no RoPE / soft-cap), whatever the envelope says, where the wrapper
    used to raise.

    ``frost_runtime_available`` says the frontend's FROST engines can actually
    run on this install: its own CuTe-DSL check (``nvidia-cutlass-dsl``
    present and not below its kernel floor). Without it the frontend's rows decline
    and the backend engine serves the graph, so the performance-driven route
    stays on fa2; the no-fa2 route and the ``1`` override are not gated by it.

    ``fixed_split_size`` / ``disable_split_kv`` are fa2's explicit split
    controls, the batch-invariance contract documented for fixed splitting
    (the same request produces the same bits whatever else is in the batch).
    cuDNN's plans have no equivalent, so a caller passing either keeps fa2
    wherever fa2 can serve the rows.

    ``FLASHINFER_DECODE_AUTO_CUDNN`` overrides: ``0`` never, ``1`` bypasses
    the FROST availability probes for benchmarking/bisection. Device and
    graph-feature compatibility checks still apply.
    """
    if override is None:
        override = os.environ.get(_DECODE_AUTO_CUDNN_ENV, "")
    override = override.strip().lower()
    if override in ("0", "false", "no", "off"):
        return False
    forced = override in ("1", "true", "yes", "on")
    if not cudnn_available or not (frontend_serves_frost_decode or forced):
        return False
    if tuple(compute_capability) not in ((10, 0), (10, 3)):
        return False
    if q_data_type not in (torch.float16, torch.bfloat16) or not (
        q_data_type == kv_data_type == o_data_type
    ):
        return False
    if num_kv_heads <= 0 or num_qo_heads % num_kv_heads != 0:
        return False
    if pos_encoding_mode != "NONE" or (logits_soft_cap or 0.0) > 0:
        return False
    if not fa2_available:
        # Nothing else can run these rows: take cudnn wherever its decode
        # path serves the plan (window included), envelope or not.
        return q_len_per_req >= 2 and head_dim in (128, 256)
    if (fixed_split_size is not None and fixed_split_size > 0) or disable_split_kv:
        # fa2's explicit split controls are its batch-invariance contract
        # (a positive fixed_split_size pins the KV split -- the planner's
        # own "unset" is -1 -- and disable_split_kv removes it); cuDNN's
        # plans have no equivalent, so a caller who asked for them keeps fa2
        # wherever fa2 can serve the rows (the no-fa2 case above has nothing
        # to keep).
        return False
    if not (frost_runtime_available or forced):
        # The frontend is new enough but its FROST engines cannot run on this
        # install (CuTe DSL below the frontend's floor): the backend engine
        # would serve the graph, ~8x slower than fa2 on these rows.
        return False
    if head_dim not in (128, 256):
        return False
    group = num_qo_heads // num_kv_heads
    if page_size in _AUTO_CUDNN_SMALL_PAGES:
        if (
            head_dim != 128
            or q_data_type != torch.bfloat16
            or q_len_per_req != 1
            or window_left >= 0
            or group not in _AUTO_CUDNN_SMALL_PAGE_GROUPS
        ):
            return False
        lo, hi = _AUTO_CUDNN_SMALL_PAGE_UNIT_GAP
        return not lo < batch_size * num_kv_heads < hi
    if page_size <= 0 or page_size % 8 != 0:
        return False
    if not (128 % page_size == 0 or page_size % 128 == 0):
        return False
    if window_left >= 0:
        return False
    units = batch_size * num_kv_heads
    if head_dim == 256:
        # Single-token rows only: multi-token d256 rows ride cuDNN's prefill
        # tile (the 32-row decode tile is not routed) and measure mixed. The
        # d256 decode tile packs the whole group into one CTA per unit, so
        # its envelope is a band of units; a wrapper that declares CUDA-graph
        # replay gets the split-KV plan and wins from 64 units (docstring).
        if q_len_per_req != 1 or group not in _AUTO_CUDNN_D256_GROUPS:
            return False
        lower = (
            _AUTO_CUDNN_D256_MIN_UNITS_REPLAY
            if replay_hint
            else _AUTO_CUDNN_D256_MIN_UNITS
        )
        return lower <= units <= _AUTO_CUDNN_D256_MAX_UNITS
    if group > 128 or 128 % group != 0:
        return False
    # Multi-token rows only at d128: single-token decode is served by cuDNN's
    # backend decode engine (the frontend ranks it ahead of the FROST tile),
    # whose standing against fa2 is mixed; see the docstring.
    if not 2 <= q_len_per_req <= 4:
        return False
    # The FROST decode tile has to be the kernel that serves the graph (it
    # packs at most 128 rows; past that cuDNN runs its prefill tile and loses)
    # and has to have enough rows per CTA and enough CTAs to beat fa2.
    rows = q_len_per_req * group
    if not _AUTO_CUDNN_MIN_ROWS <= rows <= _AUTO_CUDNN_MAX_ROWS:
        return False
    return units >= _AUTO_CUDNN_MIN_UNITS


_TRTLLM_GEN_BF16Q_FP8KV_TRANSFORM_MODES = {
    "k_only": 1,
    "separate_kv": 2,
}


def _get_bf16q_fp8kv_transform_mode(
    mode: Literal["k_only", "separate_kv"],
) -> int:
    try:
        return _TRTLLM_GEN_BF16Q_FP8KV_TRANSFORM_MODES[mode]
    except KeyError as err:
        raise ValueError(
            "bf16q_fp8kv_transform_mode must be one of 'k_only' or 'separate_kv'"
        ) from err


def _make_xqa_mtp_causal_mask(
    batch_size: int, q_len_per_req: int, device: torch.device
) -> torch.Tensor:
    num_packed_masks_per_token = (q_len_per_req + 31) // 32
    q_indices = torch.arange(q_len_per_req, device=device, dtype=torch.int32).unsqueeze(
        1
    )
    kv_indices = torch.arange(
        q_len_per_req, device=device, dtype=torch.int32
    ).unsqueeze(0)
    causal_mask = kv_indices <= q_indices

    padded_seq_len = num_packed_masks_per_token * 32
    if padded_seq_len > q_len_per_req:
        padding = torch.zeros(
            q_len_per_req,
            padded_seq_len - q_len_per_req,
            device=device,
            dtype=torch.bool,
        )
        causal_mask = torch.cat([causal_mask, padding], dim=1)

    causal_mask = causal_mask.view(q_len_per_req, num_packed_masks_per_token, 32)
    bit_positions = 1 << torch.arange(32, device=device, dtype=torch.int64)
    mask_uint32 = (
        (causal_mask.to(torch.int64) * bit_positions).sum(dim=-1).to(torch.uint32)
    )
    mask_uint32 = (
        mask_uint32.unsqueeze(0)
        .expand(batch_size, q_len_per_req, num_packed_masks_per_token)
        .contiguous()
    )
    return mask_uint32.view(torch.uint16)


def _make_block_tables_from_indptr(
    indptr_host: torch.Tensor,
    indices: torch.Tensor,
    batch_size: int,
    device: torch.device,
    *,
    block_tables: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    blocks_per_seq = (
        indptr_host[1 : batch_size + 1] - indptr_host[:batch_size]
    ).tolist()
    max_blocks_per_seq = max(blocks_per_seq) if blocks_per_seq else 0
    if block_tables is None:
        block_tables = torch.zeros(
            (batch_size, max_blocks_per_seq), dtype=torch.int32, device=device
        )
    else:
        if (
            block_tables.shape[0] != batch_size
            or block_tables.shape[1] < max_blocks_per_seq
        ):
            raise ValueError(
                "XQA MTP CUDA graph block table cannot grow after planning; "
                "pass a fixed block_tables sized for the longest sequence "
                "the graph will see."
            )
        block_tables.zero_()
    indptr_list = indptr_host.tolist()
    for i, num_blocks in enumerate(blocks_per_seq):
        if num_blocks == 0:
            continue
        start = indptr_list[i]
        block_tables[i, :num_blocks] = indices[start : start + num_blocks]
    return block_tables


def _is_xqa_mtp_decode_supported(
    device: torch.device,
    backend: str,
    use_tensor_cores: bool,
    q_len_per_req: int,
    q_data_type: torch.dtype,
    kv_data_type: torch.dtype,
    head_dim: int,
    page_size: int,
    pos_encoding_mode: str,
    logits_soft_cap: float,
    fixed_split_size: int,
    has_jit_module: bool,
    *,
    uses_cudnn: bool = False,
    use_token_head_sf: bool = False,
    disable_split_kv: bool = False,
    o_data_type: Optional[torch.dtype] = None,
) -> bool:
    if not use_tensor_cores or has_jit_module or uses_cudnn:
        return False
    if use_token_head_sf or disable_split_kv:
        return False
    if o_data_type is not None and o_data_type != q_data_type:
        return False
    if backend not in ("auto", "fa2", "fa3"):
        return False
    if q_len_per_req <= 1:
        return False
    if q_data_type not in (torch.float16, torch.bfloat16):
        return False
    if kv_data_type not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        return False
    if head_dim < 16 or head_dim > 256 or head_dim % 16 != 0:
        return False
    if page_size not in (16, 32, 64, 128):
        return False
    if pos_encoding_mode != "NONE" or logits_soft_cap != 0.0:
        return False
    if fixed_split_size != -1:
        return False
    return get_compute_capability(device)[0] in (9, 10, 12)


def _xqa_mtp_decode_has_measured_shape(
    *,
    device: torch.device,
    backend: str,
    kv_layout: str,
    use_cuda_graph: bool,
    batch_size: int,
    q_len_per_req: int,
    q_data_type: torch.dtype,
    kv_data_type: torch.dtype,
    head_dim: int,
    page_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    kv_lens_arr_host: torch.Tensor,
    window_left: int,
) -> bool:
    """Provisional SM90 graph policy limited to the stronger reported H100 shapes."""
    if backend != "auto" or not use_cuda_graph or kv_layout != "NHD":
        return False
    if q_data_type != torch.float16 or kv_data_type != torch.float16:
        return False
    if (head_dim, page_size, num_qo_heads, num_kv_heads) != (128, 16, 32, 8):
        return False
    if window_left != -1 or batch_size not in (4, 16, 64):
        return False
    if q_len_per_req not in (4, 8) or get_compute_capability(device) != (9, 0):
        return False
    if kv_lens_arr_host.ndim != 1 or kv_lens_arr_host.numel() != batch_size:
        return False
    kv_len = int(kv_lens_arr_host[0])
    if not bool(torch.all(kv_lens_arr_host == kv_len)):
        return False
    # Do not interpolate from selected medians or include near-parity cases.
    if q_len_per_req == 8 and kv_len == 8192:
        return True
    return batch_size == 16 and kv_len == 1024


@flashinfer_api
def single_decode_with_kv_cache_with_jit_module(
    jit_module: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *args,
    kv_layout: str = "NHD",
    window_left: int = -1,
    return_lse: bool = False,
):
    r"""Single-request decode using a pre-compiled JIT module.

    This is the low-level entry point used by :func:`single_decode_with_kv_cache` after
    backend dispatch; user code should normally call ``single_decode_with_kv_cache``
    directly.  This function is exposed for advanced users who already hold a compiled
    JIT module (for example to customize the attention variant via extra kernel
    arguments).

    Parameters
    ----------
    jit_module : Any
        Compiled JIT module returned by one of the ``gen_*_module`` factories.
    q : torch.Tensor
        Query tensor, shape ``[num_qo_heads, head_dim]``.
    k : torch.Tensor
        Key tensor, shape ``[kv_len, num_kv_heads, head_dim]`` (``NHD``) or
        ``[num_kv_heads, kv_len, head_dim]`` (``HND``).
    v : torch.Tensor
        Value tensor, layout matches ``k``.
    *args
        Extra positional arguments forwarded to the JIT module's ``run`` symbol
        (e.g. soft-cap or sliding-window parameters required by the chosen variant).
    kv_layout : str
        Layout of ``k`` and ``v``, either ``"NHD"`` or ``"HND"``.  Defaults to ``"NHD"``.
    window_left : int
        Left window size for sliding-window attention; ``-1`` disables it.
    return_lse : bool
        If ``True``, allocate an LSE buffer (shape ``(num_qo_heads,)``,
        ``float32``) for the kernel to write into.  Defaults to ``False``.
        **Note: the buffer is allocated and filled by the kernel but is not
        currently returned to the caller** -- this function always returns
        just ``o``.  Callers who need the LSE should use
        :func:`single_decode_with_kv_cache` instead.

    Returns
    -------
    torch.Tensor
        Output tensor with shape matching ``q``.  The LSE buffer (when
        ``return_lse=True``) is discarded; see the parameter note.
    """
    device = q.device
    tmp = torch.empty(SINGLE_KERNEL_TMP_SIZE, dtype=torch.uint8, device=device)
    o = torch.empty_like(q)
    if return_lse:
        lse = torch.empty((q.size(0)), dtype=torch.float32, device=device)
    else:
        lse = None
    jit_module.run(
        q,
        k,
        v,
        tmp,
        o,
        lse,
        TensorLayout[kv_layout].value,
        window_left,
        *args,
    )
    return o


@overload
def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    use_tensor_cores: bool = False,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    use_tensor_cores: bool = False,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: Literal[True] = True,
) -> Tuple[torch.Tensor, torch.Tensor]: ...


@flashinfer_api(trace=single_decode_with_kv_cache_trace)
def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    use_tensor_cores: bool = False,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Decode attention with a KV cache for a single request and return the attention output.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor, shape: ``[num_qo_heads, head_dim]``.
    k : torch.Tensor
        The key tensor, shape: ``[kv_len, num_kv_heads, head_dim]`` if :attr:`kv_layout`
        is ``NHD``, or ``[num_kv_heads, kv_len, head_dim]`` if :attr:`kv_layout` is
        ``HND``.
    v : torch.Tensor
        The value tensor, shape: ``[kv_len, num_kv_heads, head_dim]`` if
        :attr:`kv_layout` is ``NHD``, or ``[num_kv_heads, kv_len, head_dim]`` if
        :attr:`kv_layout` is ``HND``.
    kv_layout : str
        The layout of the input k/v tensors, could be either ``NHD`` or ``HND``.
    pos_encoding_mode : str
        The position encoding applied inside attention kernels, could be
        ``NONE``/``ROPE_LLAMA`` (LLAMA style rotary embedding) /``ALIBI``.
        Defaults to ``NONE``.
    use_tensor_cores: bool
        Whether to use tensor cores for the computation. Will be faster for large group
        size in grouped query attention. Defaults to ``False``.
    q_scale : Optional[float]
        The calibration scale of query for fp8 input, if not provided, will be set to ``1.0``.
    k_scale : Optional[float]
        The calibration scale of key for fp8 input, if not provided, will be set to ``1.0``.
    v_scale : Optional[float]
        The calibration scale of value for fp8 input, if not provided, will be set to ``1.0``.
    window_left : int
        The left (inclusive) window size for the attention window, when set to ``-1``, the window
        size will be set to the full length of the sequence. Defaults to ``-1``.
    logits_soft_cap : Optional[float]
        The attention logits soft capping value (used in Gemini, Grok and Gemma-2, etc.), if not
        provided, will be set to ``0``. If greater than 0, the logits will be capped according to
        formula:
        :math:`\texttt{logits_soft_cap} \times \mathrm{tanh}(x / \texttt{logits_soft_cap})`,
        where :math:`x` is the input logits.
    sm_scale : Optional[float]
        The scale of softmax, if not provided, will be set to ``1 / sqrt(head_dim)``.
    rope_scale : Optional[float]
        The scale used in RoPE interpolation, if not provided, will be set to ``1.0``.
    rope_theta : Optional[float]
        The theta used in RoPE, if not provided, will be set to ``1e4``.
    return_lse : bool
        Whether to return the log sum exp value of the attention logits.

    Returns
    -------
    Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If :attr:`return_lse` is ``False``, the attention output, shape: ``[qo_len, num_qo_heads, head_dim_vo]``.
        If :attr:`return_lse` is ``True``, a tuple of two tensors:

        * The attention output, shape: ``[num_qo_heads, head_dim_vo]``.
        * The log sum exp value, shape: ``[num_qo_heads]``.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> kv_len = 4096
    >>> num_qo_heads = 32
    >>> num_kv_heads = 32
    >>> head_dim = 128
    >>> q = torch.randn(num_qo_heads, head_dim).half().to("cuda:0")
    >>> k = torch.randn(kv_len, num_kv_heads, head_dim).half().to("cuda:0")
    >>> v = torch.randn(kv_len, num_kv_heads, head_dim).half().to("cuda:0")
    >>> o = flashinfer.single_decode_with_kv_cache(q, k, v)
    >>> o.shape
    torch.Size([32, 128])

    Note
    ----
    The ``num_qo_heads`` must be a multiple of ``num_kv_heads``. If ``num_qo_heads`` is
    not equal to ``num_kv_heads``, the function will use
    `grouped query attention <https://arxiv.org/abs/2305.13245>`_.
    """
    _check_pos_encoding_mode(pos_encoding_mode)
    _check_kv_layout(kv_layout)
    tmp = torch.empty(SINGLE_KERNEL_TMP_SIZE, dtype=torch.uint8, device=q.device)
    head_dim = q.shape[-1]
    if logits_soft_cap is None:
        logits_soft_cap = 0.0
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    if q_scale is not None:
        sm_scale *= q_scale
    if k_scale is not None:
        sm_scale *= k_scale
    if rope_scale is None:
        rope_scale = 1.0
    if rope_theta is None:
        rope_theta = 1e4
    num_qo_heads = q.shape[0]

    lse = None
    if return_lse:
        lse = torch.empty((num_qo_heads,), dtype=torch.float32, device=q.device)

    if use_tensor_cores:
        out = torch.empty_like(q.unsqueeze(0))
        get_single_prefill_module(
            "fa2",
            q.dtype,
            k.dtype,
            q.dtype,
            head_dim,  # head_dim_qk
            head_dim,  # head_dim_vo
            PosEncodingMode[pos_encoding_mode].value,
            window_left != -1,  # use_sliding_window
            logits_soft_cap > 0,  # use_logits_soft_cap
            False,  # use_fp16_qk_reduction
        ).run(
            q.unsqueeze(0),
            k,
            v,
            tmp,
            out,
            lse.unsqueeze(0) if lse is not None else None,
            MaskMode.NON_CAUSAL.value,
            TensorLayout[kv_layout].value,
            window_left,
            None,  # packed_custom_mask
            get_alibi_slopes(num_qo_heads, device=q.device)
            if pos_encoding_mode == "ALIBI"
            else None,
            logits_soft_cap,
            sm_scale,
            None,  # scale_q, not supported yet
            None,  # scale_k
            None,  # scale_v
            rope_scale,
            rope_theta,
        )
        out = out.squeeze(0)
        if return_lse:
            lse = lse.squeeze(0)
    else:
        out = torch.empty_like(q)
        get_single_decode_module(
            q.dtype,
            k.dtype,
            q.dtype,
            head_dim,  # head_dim_qk
            head_dim,  # head_dim_vo
            PosEncodingMode[pos_encoding_mode].value,
            window_left != -1,  # use_sliding_window
            logits_soft_cap > 0,  # use_logits_soft_cap
        ).run(
            q,
            k,
            v,
            tmp,
            out,
            lse,
            get_alibi_slopes(num_qo_heads, device=q.device)
            if pos_encoding_mode == "ALIBI"
            else None,
            TensorLayout[kv_layout].value,
            window_left,
            logits_soft_cap,
            sm_scale,
            rope_scale,
            rope_theta,
        )

    if v_scale is not None:
        # TODO(Zihao): fused into kernel
        if out.itemsize == 1:
            out = (out.to(float) * v_scale).to(out.dtype)
        else:
            out *= v_scale
    if return_lse:
        return out, lse
    else:
        return out


def _batch_invariant_decode_causal(
    q_len_per_req: int, is_causal: Optional[bool]
) -> bool:
    """The mask mode of the batch-invariant decode class: a single token per request is the causal class whatever
    ``is_causal`` says; multi-token decode is causal unless ``is_causal=False``."""
    return True if q_len_per_req <= 1 or is_causal is None else bool(is_causal)


def _cudnn_auto_table_extent(longest: int, page_size: int) -> Tuple[int, int]:
    # cuDNN bakes max_seq_len_kv and the block-table width into the built graph,
    # so bucket both: consecutive decode steps then replay one cached graph
    # instead of rebuilding it every time the longest sequence grows by a page.
    max_kv_len = (
        -(-longest // _CUDNN_DECODE_MAX_KV_BUCKET) * _CUDNN_DECODE_MAX_KV_BUCKET
    )
    return max_kv_len, -(-max_kv_len // page_size)


# Host fields a failing plan may rebind before it raises (eager mode rebinds the
# page buffers). Graph-mode buffers are written in place, after validation.
_PLAN_ROUTE_STATE = (
    "_cudnn_auto",
    "_backend",
    "_use_tensor_cores",
    "_use_token_head_sf",
    "_block_tables",
    "_user_block_tables",
    "_max_kv_len",
    "_page_size",
    "_paged_kv_indptr_buf",
    "_paged_kv_indices_buf",
    "_paged_kv_last_page_len_buf",
    "_qo_indptr_buf",
    "_cached_q_data_type",
    "_cached_kv_data_type",
    "_cached_o_data_type",
    "_batch_size",
    "_num_qo_heads",
    "_num_kv_heads",
)
_UNSET = object()


def _keep_route_on_failure(plan):
    # A plan that raises leaves the wrapper serving its previous plan.
    @functools.wraps(plan)
    def wrapper(self, *args, **kwargs):
        saved = {k: getattr(self, k, _UNSET) for k in _PLAN_ROUTE_STATE}
        try:
            return plan(self, *args, **kwargs)
        except BaseException:
            for k, v in saved.items():
                if v is not _UNSET:
                    setattr(self, k, v)
                elif hasattr(self, k):
                    delattr(self, k)
            raise

    return wrapper


class BatchDecodeWithPagedKVCacheWrapper:
    r"""Wrapper class for decode attention with a paged KV cache (first proposed in
    `vLLM <https://arxiv.org/abs/2309.06180>`_) for a batch of requests.

    Check :ref:`our tutorial<kv-layout>` for page table layout.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> num_layers = 32
    >>> num_qo_heads = 64
    >>> num_kv_heads = 8
    >>> head_dim = 128
    >>> max_num_pages = 128
    >>> page_size = 16
    >>> # allocate 128MB workspace buffer
    >>> workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    >>> decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
    ...     workspace_buffer, "NHD"
    ... )
    >>> batch_size = 7
    >>> kv_page_indices = torch.arange(max_num_pages).int().to("cuda:0")
    >>> kv_page_indptr = torch.tensor(
    ...     [0, 17, 29, 44, 48, 66, 100, 128], dtype=torch.int32, device="cuda:0"
    ... )
    >>> # 1 <= kv_last_page_len <= page_size
    >>> kv_last_page_len = torch.tensor(
    ...     [1, 7, 14, 4, 3, 1, 16], dtype=torch.int32, device="cuda:0"
    ... )
    >>> kv_cache_at_layer = [
    ...     torch.randn(
    ...         max_num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device="cuda:0"
    ...     ) for _ in range(num_layers)
    ... ]
    >>> # create auxiliary data structures for batch decode attention
    >>> decode_wrapper.plan(
    ...     kv_page_indptr,
    ...     kv_page_indices,
    ...     kv_last_page_len,
    ...     num_qo_heads,
    ...     num_kv_heads,
    ...     head_dim,
    ...     page_size,
    ...     pos_encoding_mode="NONE",
    ...     data_type=torch.float16
    ... )
    >>> outputs = []
    >>> for i in range(num_layers):
    ...     q = torch.randn(batch_size, num_qo_heads, head_dim).half().to("cuda:0")
    ...     kv_cache = kv_cache_at_layer[i]
    ...     # compute batch decode attention, reuse auxiliary data structures for all layers
    ...     o = decode_wrapper.run(q, kv_cache)
    ...     outputs.append(o)
    ...
    >>> outputs[0].shape
    torch.Size([7, 64, 128])

    Note
    ----
    To accelerate computation, FlashInfer's batch decode attention creates some
    auxiliary data structures, these data structures can be reused across multiple
    batch decode attention calls (e.g. different Transformer layers). This wrapper class
    manages the lifecycle of these data structures.
    """

    @flashinfer_api
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        use_tensor_cores: bool = False,
        paged_kv_indptr_buffer: Optional[torch.Tensor] = None,
        paged_kv_indices_buffer: Optional[torch.Tensor] = None,
        paged_kv_last_page_len_buffer: Optional[torch.Tensor] = None,
        backend: str = "auto",
        jit_args: Optional[List[Any]] = None,
        jit_kwargs: Optional[Dict[str, Any]] = None,
        *,
        batch_invariant: bool = False,
    ) -> None:
        r"""Constructor of :class:`BatchDecodeWithPagedKVCacheWrapper`.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor. Must be initialized to 0 for its first use.
            The user-reserved float workspace buffer used to store intermediate attention results
            in the split-k algorithm. The recommended size is 128MB, the device of the workspace
            buffer should be the same as the device of the input tensors. The buffer must be
            16-byte aligned; tensors created by ``torch.empty`` satisfy this on supported devices.

        kv_layout : str
            The layout of the input k/v tensors, could be either ``NHD`` or ``HND``.

        use_cuda_graph : bool
            Whether to enable CUDAGraph for batch decode attention, if enabled, the
            auxiliary data structures will be stored as the provided buffers. The ``batch_size``
            cannot change during the lifecycle of this wrapper when CUDAGraph is enabled.

        use_tensor_cores : bool
            Whether to use tensor cores for the computation. Will be faster for large group
            size in grouped query attention. Defaults to ``False``.

        paged_kv_indptr_buffer : Optional[torch.Tensor]
            The user reserved buffer on GPU to store the indptr of the paged kv cache, the size
            of the buffer should be ``[batch_size + 1]``.
            Only needed when ``use_cuda_graph`` is ``True``.

        paged_kv_indices_buffer : Optional[torch.Tensor]
            The user reserved buffer on GPU to store the page indices of the paged kv cache,
            should be large enough to store the maximum number of page indices
            (``max_num_pages``) during the lifecycle of this wrapper.
            Only needed when ``use_cuda_graph`` is ``True``.

        paged_kv_last_page_len_buffer : Optional[torch.Tensor]
            The user reserved buffer on GPU to store the number of entries in the last page, the
            size of the buffer should be ``[batch_size]``.
            Only needed when ``use_cuda_graph`` is ``True``.

        backend : str
            The implementation backend, could be ``auto``/``fa2``/``fa3``/``trtllm-gen``/
            ``cute-dsl``/``cudnn``. Defaults to ``auto``.
            If set to ``auto``, the wrapper will automatically choose the backend based on the
            device architecture and kernel availability. On SM100 / SM103 with
            cudnn-frontend 1.30+ installed, ``auto`` resolves to ``cudnn`` for multi-token
            decode rows (``2 <= q_len_per_req <= 4``, speculative / MTP verification) of
            fp16 / bf16 head_dim-128 GQA models whose group divides 128, without RoPE /
            soft-cap / window, when cuDNN's default SM100 engine serves them with its FROST
            decode tile and that tile has enough work: ``q_len_per_req * group`` in
            [32, 128] rows per CTA and ``batch_size * num_kv_heads >= 64`` CTAs, where it
            measures at 0.35-0.95x fa2 (see ``_auto_decode_prefers_cudnn``); single-token
            decode stays on fa2, except head_dim-256 GQA models (groups 4, 8, 16) with
            ``batch_size * num_kv_heads`` in [96, 256], where cuDNN's d256 decode tile
            measures at 0.5-0.95x fa2 (from 64 under ``use_cuda_graph=True`` on
            cudnn-frontend 1.31+, which is told the graph is replayed and splits KV).
            Multi-token rows without tensor cores have no fa2 kernel,
            so there ``auto`` takes ``cudnn`` for every plan its decode path can run (such a
            plan used to raise). A caller-owned ``block_tables`` narrower than 2048 tokens
            keeps fa2 on cudnn-frontend 1.30 (its placement puts the backend's prefill-class
            engine first below that; 1.31+ lifts the limit). ``auto`` takes ``cudnn`` only
            where the frontend's FROST engines can run (its own CuTe-DSL check:
            ``nvidia-cutlass-dsl`` 4.7.0 or newer, above the 4.6.2 the packages' dependency
            metadata admit), and callers that pin fa2's KV split (``fixed_split_size`` /
            ``disable_split_kv``, the batch-invariance controls) keep fa2 wherever it can
            serve the rows. ``resolved_backend`` reports the choice after :meth:`plan`.
            ``FLASHINFER_DECODE_AUTO_CUDNN=0`` keeps fa2, ``=1`` applies the rule on an older
            frontend too. Under CUDA graphs (``use_cuda_graph=True``) ``auto`` takes ``cudnn``
            only when :meth:`plan` receives a caller-owned ``block_tables`` (the auto-built
            table is captured at its first width and cannot grow) or when fa2 cannot serve
            the rows (``q_len_per_req > 1`` without tensor cores); the resolution then becomes
            part of the frozen graph shape and a later :meth:`plan` may not change it.
            The ``cute-dsl`` backend uses the CuTe DSL GQA decode kernel for Blackwell
            (SM100+) and only supports a subset of features (equal head_dim_qk/vo,
            no RoPE/ALiBi/soft-cap).
            The ``cudnn`` backend runs cuDNN's paged SDPA decode graph
            (:func:`flashinfer.decode.cudnn_batch_decode_with_kv_cache`). It supports
            fp16/bf16 q/kv/o of one dtype, GQA, ``return_lse``, CUDA graphs,
            multi-token decode (``q_len_per_req > 1``, bottom-right causal), a left
            sliding window (``window_left``) and attention ``sinks``, but not RoPE,
            soft-cap or NVFP4 KV. An FP8 KV cache takes an FP8 query of the same
            dtype (``q_data_type == kv_data_type``, ``o_data_type`` fp16 / bf16):
            the caller quantizes q and passes ``q_scale`` / ``k_scale`` /
            ``v_scale`` to :meth:`run` as descales (scalars or scalar float32
            device tensors, read at execution); a bf16 query with an FP8 cache
            and FP8 with ``sinks`` are rejected. A sink at ``q_len_per_req == 1`` is served when
            the cuDNN stack's SDPA engines accept it (cudnn-frontend 1.30+ with the
            FROST engines enabled); otherwise, the backend engine raises a not-supported error
            at the first run.
            Pass a fixed ``block_tables`` to :meth:`plan` when capturing CUDA graphs so
            the captured block-table buffer is stable across re-plans.
            On SM90, tensor-core ``auto`` graph-mode wrappers may select XQA MTP
            for FP16 NHD, page16, head128, 32Q/8KV-head plans with uniform KV
            lengths: q8/KV8192 at batch4/16/64, or q4/q8/KV1024 at batch16.
            This provisional rule excludes ordinary wrappers, explicit backends,
            q2 and unmeasured shapes. It is based on selected historical H100
            graph results, not a guarantee of gains on every SM90 GPU. The
            preferred route is frozen for graph-mode wrappers; changes in
            eligibility require a separate wrapper and graph capture. Eager
            warmups of such wrappers use their selected graph-mode route.
            ``workspace_size`` is unavailable for XQA-selected shapes.

        batch_invariant : bool
            Keyword-only. ``True`` runs the batch-invariant attention class (``flashinfer.batch_invariant``: same bits for a token
            whatever the batch, its neighbours, the configuration, the SM count, and whether it runs as prefill or decode) and
            requires ``backend="auto"``. The mask mode is a class dimension: multi-token decode (``q_len_per_req > 1``) runs the
            causal class (bottom-right aligned, optional ``window_left``) or, with ``is_causal=False``, the non-causal class (every
            token sees its request's whole key range; no window); a single token per request is the causal class either way. Both
            mask modes are available for every KV cache format below (the non-causal class of a format has its own fingerprint). The
            KV cache is bf16 (the class ``attention.bf16``), fp8 (``kv_data_type`` ``torch.float8_e4m3fn`` / ``torch.float8_e5m2``
            at ``plan()``: the classes ``attention.e4m3kv`` / ``attention.e5m2kv``, with the per-tensor ``k_scale`` / ``v_scale`` of
            ``run()`` as the only scales; the fp8 values are widened exactly, the key scale enters the softmax constant and the
            value scale multiplies once before the output rounding) or packed NVFP4 (``kv_data_type=torch.uint8``: the class
            ``attention.nvfp4kv``, the ``kv_cache_sf`` e4m3 block scales of ``run()`` plus the same per-tensor scales; each value
            times its block scale is an exact bf16 leaf; the K block scales are linear and the V block scales are linear unless
            ``plan(v_sf_swizzled=True)`` states TRT-LLM's 4-token interleaved layout -- the layout is not detectable, so a cache
            written for ``trtllm-gen`` must be planned with it). An fp8 cache planned with ``use_token_head_sf=True`` runs the
            classes ``attention.e4m3kv_th`` / ``attention.e5m2kv_th``: ``run(kv_cache_sf=(k_sf, v_sf))`` brings one ``float32``
            scale per (token, KV head) (the cache's shape minus the head dim; any strides); the fp8 values are widened exactly and
            each scale enters once per key: key ``j``'s score is multiplied by ``k_sf_j`` before the softmax and its softmax weight
            by ``v_sf_j`` before the bf16 rounding that forms the P operand of the PV product (the normaliser sums the unscaled
            weights). Inputs outside the classes (q / o dtypes other than bf16, non-unit scales of an unscaled operand, head dims
            other than 64 / 128 / 256, a window with ``is_causal=False``, logits soft cap, custom masks, RoPE) raise
            :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`; nothing falls back. Unit scales: ``q_scale`` (and
            the output scale) of ``None`` or exactly ``1.0`` is the unscaled bf16 operand of every class and is accepted, as are
            ``k_scale`` / ``v_scale`` of ``None`` or ``1.0`` with a bf16 KV cache or a ``use_token_head_sf`` plan; any other value
            raises. A scale is a number or a one-element floating-point tensor; a device tensor is read back once per tensor version
            (not per call) and must have been passed to a call before a CUDA-graph capture of ``run()``.
            ``return_lse=True`` returns the class's LSE member (fp32; the output bits are the same with and without it).
            ``run(..., sinks=)`` with an fp32 ``[num_qo_heads]`` tensor runs the class's sink member (one virtual key per head in the softmax
            denominator, merged once after the row's last chunk; the LSE includes it). Both members exist in both mask
            modes and for every KV cache format, with their own receipts per mode and format: the LSE of a low-bit class is
            that of its scaled scores (the key scale is part of the softmax constant, or of each key's score with
            ``use_token_head_sf``) and no value scale enters it; the sink has no value, so the value scale multiplies the
            output alone. CUDA graphs: capture
            ``run()`` after ``plan()``; a replay reproduces the planned batch, and a new ``plan()`` needs a new capture --
            unless the wrapper is built with ``use_cuda_graph=True``, which has the contract of the other backends: the
            ``paged_kv_*_buffer`` tensors (int32, on the device) are given, the batch size and ``q_len_per_req`` are fixed
            for the wrapper's lifetime (a change raises ``ValueError``), the mask mode, head counts, head dim, page size, window,
            ``sm_scale`` and -- from the first ``run()`` -- the LSE mode and the presence of sinks are frozen (a change
            raises :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`), and ``plan()`` or
            :func:`flashinfer.decode.fast_decode_plan` before every replay refreshes the KV lengths and the page table
            that the captured ``run()`` follows, with the bits of an eager call on the same batch. A request
            without pages (a padded slot) is a null request, with and without ``use_cuda_graph``: zeros in its output
            rows and ``-inf`` in its LSE, or with sinks the LSE of the sink alone; a request with fewer keys than
            ``q_len_per_req`` is refused. A full ``plan()`` range-checks the page indices; ``fast_decode_plan`` under
            ``use_cuda_graph=True`` does not (the caller's page table is trusted, as on the regular fast path). ``plan()`` runs a host-side planner whose cost
            grows with the number of requests (of the order of 10 us per request).

            Serving call shapes: the arguments the class does not consume are accepted at the values that ask for
            nothing and raise at every other value -- ``q_scale`` / ``k_scale`` / ``v_scale`` of ``None`` or exactly
            ``1.0`` (``k_scale`` / ``v_scale`` are operands of the per-tensor low-bit KV classes), ``seq_lens`` / ``block_tables`` that restate the page table,
            ``fixed_split_size`` (``None`` / ``-1`` or any positive size: not used, the chunk length is a class constant)
            and ``disable_split_kv`` (either value: the plan is the default plan). None of them
            changes an output bit.

            Low-bit KV caches under ``use_cuda_graph=True``: every class above runs under graphs with this contract and
            the bits of an eager call of the class on the same batch. The KV cache dtype, ``use_token_head_sf`` and
            ``v_sf_swizzled`` are frozen at the first plan (:func:`flashinfer.decode.fast_decode_plan` restates the dtype and keeps the other two). The ``kv_cache_sf`` scale tensors of the capture are read in
            place by every replay. The per-tensor ``k_scale`` / ``v_scale`` are constants of the captured launch: they
            are frozen at the first ``run()`` (a later ``run()`` with another value raises
            :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`; a cache with other per-tensor scales
            needs another wrapper), and a device-tensor scale must have been passed to a call before the capture.

        jit_args : Optional[List[Any]]
            If provided, the wrapper will use the provided arguments to create the JIT module,
            otherwise, the wrapper will use default attention implementation.

        jit_kwargs : Optional[Dict[str, Any]]
            The keyword arguments to create the JIT module, defaults to None.
        """
        if backend == "prims-ts":
            raise NotImplementedError(
                "BatchDecodeWithPagedKVCacheWrapper uses CSR page metadata and "
                "does not support backend='prims-ts'; use "
                "flashinfer.attention.prims_ts.BatchDecodePagedTSWrapper with "
                "dense int32 [batch_size, max_pages] block_tables and int32 "
                "[batch_size] seq_lens"
            )
        _check_workspace_buffer_alignment(
            float_workspace_buffer, "float_workspace_buffer"
        )
        self._batch_invariant = None
        if batch_invariant:
            from .attention.batch_invariant.wrappers import BatchInvariantAttention

            self._batch_invariant = BatchInvariantAttention(
                float_workspace_buffer,
                kv_layout,
                "decode",
                backend,
                jit_args,
                use_cuda_graph=use_cuda_graph,
            )

        _check_kv_layout(kv_layout)

        if backend in ("cute-dsl", "cudnn") and jit_args is not None:
            raise NotImplementedError(
                f"{backend} backend does not support jit_args customization"
            )
        if jit_args is not None:
            if use_tensor_cores:
                self._jit_module = get_batch_prefill_jit_module(
                    jit_args[0],
                    gen_customize_batch_prefill_module(
                        backend, *jit_args, **(jit_kwargs or {})
                    ).build_and_load(),
                )
            else:
                self._jit_module = get_batch_decode_jit_module(
                    jit_args[0],
                    gen_customize_batch_decode_module(
                        *jit_args, **(jit_kwargs or {})
                    ).build_and_load(),
                )
            # jit_args[7] is additional_tensor_names from gen_customize_batch_decode/prefill_module
            self._jit_additional_tensor_names = list(jit_args[7])
        else:
            self._jit_module = None
            self._jit_additional_tensor_names = []

        self._kv_layout = kv_layout
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        # The batch-invariant class keeps its plan in its own buffers and never reads the integer workspace.
        int_workspace_bytes = (
            0 if self._batch_invariant is not None else 8 * 1024 * 1024
        )
        self._int_workspace_buffer = torch.empty(
            (int_workspace_bytes,), dtype=torch.uint8, device=self.device
        )
        self._pin_memory_int_workspace_buffer = torch.empty(
            (int_workspace_bytes,),
            dtype=torch.uint8,
            pin_memory=True,
            device="cpu",
        )
        self._kv_lens_buffer: Optional[torch.Tensor] = None
        if backend in ("trtllm-gen", "cute-dsl", "cudnn"):
            self._kv_lens_buffer = torch.empty(
                (32768,), dtype=torch.int32, device=self.device
            )
        self._trtllm_gen_multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None
        self._cudnn_block_tables: Optional[torch.Tensor] = None
        # cudnn backend: the graph prepared at the first run() after plan() (validated
        # once, per-step run() rebinds only the tensors that change) and the planned
        # per-batch KV-length view it binds.
        self._cudnn_prepared: Optional[CudnnDecodeGraph] = None
        self._cudnn_kv_lens_view: Optional[torch.Tensor] = None
        self._cudnn_q_lens_view: Optional[torch.Tensor] = None
        self._cudnn_q_lens_shape: Optional[tuple[int, int]] = None

        if use_cuda_graph:
            if not torch.is_tensor(paged_kv_indptr_buffer):
                raise ValueError(
                    "paged_kv_indptr_buffer should be a torch.Tensor in cudagraph mode"
                )
            if not torch.is_tensor(paged_kv_indices_buffer):
                raise ValueError(
                    "paged_kv_indices_buffer should be a torch.Tensor in cudagraph mode"
                )
            if not torch.is_tensor(paged_kv_last_page_len_buffer):
                raise ValueError(
                    "paged_kv_last_page_len_buffer should be a torch.Tensor in cudagraph mode"
                )
            self._fixed_batch_size = len(paged_kv_last_page_len_buffer)
            if len(paged_kv_indptr_buffer) != self._fixed_batch_size + 1:
                raise ValueError(
                    "The size of paged_kv_indptr_buffer should be batch_size + 1"
                )
        else:
            self._fixed_batch_size = 0

        self._paged_kv_indptr_buf = paged_kv_indptr_buffer
        self._paged_kv_indices_buf = paged_kv_indices_buffer
        self._paged_kv_last_page_len_buf = paged_kv_last_page_len_buffer
        if self._batch_invariant is not None and use_cuda_graph:
            self._batch_invariant.bind_graph_buffers(
                paged_kv_indptr_buffer,
                paged_kv_indices_buffer,
                paged_kv_last_page_len_buffer,
            )
        self._use_tensor_cores = use_tensor_cores or backend in (
            "trtllm-gen",
            "cute-dsl",
        )
        self._use_cuda_graph = use_cuda_graph

        if use_tensor_cores:
            if use_cuda_graph:
                # Created once; plan() rewrites the values when
                # q_len_per_req > 1.
                self._qo_indptr_buf = torch.arange(
                    self._fixed_batch_size + 1,
                    dtype=torch.int32,
                    device=float_workspace_buffer.device,
                )
        self._backend = backend
        # backend="auto" is re-resolved at every plan(); the tensor-core path
        # rewrites self._backend to its pick, so remember what was asked for. The
        # token-head-scale check in plan() keys off this value so a prior
        # auto-resolved plan does not leak into a later token-head plan.
        self._requested_backend = backend
        self._cudnn_auto = False
        self._cudnn_auto_frozen: Optional[bool] = None

        self._cute_dsl_wrapper = None
        if backend == "cute-dsl":
            from .cute_dsl.attention import BatchDecodePagedCuteDSLWrapper

            self._cute_dsl_wrapper = BatchDecodePagedCuteDSLWrapper(
                float_workspace_buffer, use_cuda_graph=use_cuda_graph
            )

        self._xqa_mtp_decode_frozen: Optional[bool] = None
        self._use_xqa_mtp_decode = False
        self._xqa_mtp_causal_mask: Optional[torch.Tensor] = None
        self._xqa_mtp_block_tables: Optional[torch.Tensor] = None
        self._xqa_mtp_q_len_per_req = 1

    @property
    def use_tensor_cores(self) -> bool:
        return self._use_tensor_cores

    @property
    def _uses_cudnn(self) -> bool:
        return self._backend == "cudnn" or self._cudnn_auto

    def _auto_prefers_cudnn(
        self,
        q_data_type,
        kv_data_type,
        o_data_type,
        head_dim,
        num_qo_heads,
        num_kv_heads,
        batch_size,
        page_size,
        pos_encoding_mode,
        window_left,
        logits_soft_cap,
        q_len_per_req,
        *,
        user_block_tables: bool,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
    ) -> bool:
        # Both plan() and workspace_size() must select the same backend.
        # A caller-provided JIT module must not be replaced by auto routing.
        if self._requested_backend != "auto" or self._jit_module is not None:
            return False
        # Under CUDA graphs the auto-built block table is captured at its first
        # width and cannot grow (_plan_cudnn raises when a later plan crosses
        # the 1024-token bucket), while fa2 replans inside its preallocated
        # buffers: keep auto on fa2 there unless the caller owns the table, or
        # fa2 cannot serve the rows at all (multi-token decode without tensor
        # cores, which plan() rejected before cudnn could take it).
        if (
            self.is_cuda_graph_enabled
            and not user_block_tables
            and not (q_len_per_req > 1 and not self.use_tensor_cores)
        ):
            return False
        cc = get_compute_capability(self.device)
        return _auto_decode_prefers_cudnn(
            compute_capability=cc,
            frontend_serves_frost_decode=cudnn_frontend_serves_frost_decode(cc),
            cudnn_available=_CUDNN_GRAPH_AVAILABLE,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            o_data_type=o_data_type,
            head_dim=head_dim,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            batch_size=batch_size,
            page_size=page_size,
            pos_encoding_mode=pos_encoding_mode,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            q_len_per_req=q_len_per_req,
            # The CUDA-core decode kernel is single-token: multi-token rows
            # without tensor cores have no fa2 kernel to compare against.
            fa2_available=self.use_tensor_cores or q_len_per_req <= 1,
            # The frontend's own CuTe-DSL check: new enough for the FROST rows
            # to run, not just a new enough frontend version.
            frost_runtime_available=cudnn_frontend_frost_runtime_available(),
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
            # A CUDA-graph wrapper tells cudnn-frontend the graph is
            # replayed (prepare_cudnn_batch_decode); its d256 decode tile
            # then splits KV, which widens the single-token d256 band.
            replay_hint=self.is_cuda_graph_enabled,
        )

    @property
    def resolved_backend(self) -> str:
        r"""The backend reported by this wrapper.

        The last :meth:`plan` resolves ``backend="auto"`` to ``"cudnn"``
        when the auto rule picked cuDNN, the tensor-core pick (``"fa2"`` / ``"fa3"``)
        otherwise, ``"fa2"`` for the CUDA-core decode kernel. An explicit backend
        reports itself; a tensor-core ``auto`` wrapper reports ``"auto"`` before its
        first :meth:`plan`. An auto-selected XQA MTP plan reports ``"xqa"``;
        unsupported per-call options can still use the fallback. A wrapper built with
        ``batch_invariant=True`` reports ``"batch_invariant"``.
        """
        if self._batch_invariant is not None:
            return "batch_invariant"
        if getattr(self, "_use_xqa_mtp_decode", False):
            return "xqa"
        if self._cudnn_auto:
            return "cudnn"
        if self._backend == "auto" and not self._use_tensor_cores:
            return "fa2"
        return self._backend

    @property
    def is_cuda_graph_enabled(self) -> bool:
        return self._use_cuda_graph

    def reset_workspace_buffer(
        self, float_workspace_buffer: torch.Tensor, int_workspace_buffer: torch.Tensor
    ) -> None:
        r"""Reset the workspace buffer.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The new float workspace buffer, the device of the new float workspace buffer should
            be the same as the device of the input tensors.

        int_workspace_buffer : torch.Tensor
            The new int workspace buffer, the device of the new int workspace buffer should
            be the same as the device of the input tensors.
        """
        _check_workspace_buffer_alignment(
            float_workspace_buffer, "float_workspace_buffer"
        )
        _check_workspace_buffer_alignment(int_workspace_buffer, "int_workspace_buffer")
        if self._batch_invariant is not None:
            self._batch_invariant.reset_workspace(float_workspace_buffer)
        self._cudnn_prepared = None
        self._float_workspace_buffer = float_workspace_buffer
        self._int_workspace_buffer = int_workspace_buffer
        self._pin_memory_int_workspace_buffer = torch.empty(
            (0,) if self._batch_invariant is not None else int_workspace_buffer.shape,
            dtype=self._int_workspace_buffer.dtype,
            device="cpu",
            pin_memory=True,
        )

    @flashinfer_api
    def workspace_size(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        pos_encoding_mode: str = "NONE",
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        q_data_type: Optional[Union[str, torch.dtype]] = "float16",
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Optional[Union[str, torch.dtype]] = None,
        data_type: Optional[Union[str, torch.dtype]] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        q_len_per_req: int = 1,
        is_causal: Optional[bool] = None,
        *,
        split_kv_headroom: int = 0,
    ) -> Tuple[int, int]:
        r"""Return the caller-owned workspace size required by :meth:`plan`.

        The returned tuple is ``(float_workspace_size, int_workspace_size)`` in
        bytes.  The inputs follow :meth:`plan`; host-side planning tensors such
        as ``indptr`` and ``last_page_len`` are copied to CPU in the same way as
        :meth:`plan`.  The wrapper's float workspace buffer is only used as the
        device/stream selector for the underlying module query.  This method
        does not allocate buffers and does not mutate cached plan state.

        This query is not available for ``cute-dsl``, ``trtllm-gen``, ``cudnn``,
        or ``cutile`` backends and raises ``NotImplementedError`` for them.

        Under ``batch_invariant=True`` the size is that of the split-KV plan of
        the mask mode :meth:`plan` will run, so pass the same ``q_len_per_req``,
        ``is_causal`` and ``window_left`` as to :meth:`plan`: the two classes
        plan different units for the same batch, and an input :meth:`plan`
        refuses raises the same
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` here.

        Parameters
        ----------
        indptr : torch.Tensor
            The indptr of the paged kv cache, shape: ``[batch_size + 1]``, dtype: ``torch.int32``
        indices : torch.Tensor
            The page indices of the paged kv cache, shape: ``[indptr[-1]]``, dtype: ``torch.int32``
        last_page_len : torch.Tensor
            The number of entries in the last page of each request in the paged kv
            cache, shape: ``[batch_size]``, dtype: ``torch.int32``
        num_qo_heads : int
            The number of query/output heads.
        num_kv_heads : int
            The number of key/value heads.
        head_dim : int
            The dimension of the heads.
        page_size : int
            The page size of the paged kv cache.
        pos_encoding_mode : str
            The position encoding applied inside attention kernels, could be
            ``NONE``/``ROPE_LLAMA`` (LLAMA style rotary embedding) /``ALIBI``.
            Defaults to ``NONE``.
        window_left : int
            The left (inclusive) window size for the attention window, when set to ``-1``, the window
            size will be set to the full length of the sequence. Defaults to ``-1``.
        logits_soft_cap : Optional[float]
            The attention logits soft capping value (used in Gemini, Grok and Gemma-2, etc.), if not
            provided, will be set to ``0``.
        q_data_type : Optional[Union[str, torch.dtype]]
            The data type of the query tensor, defaults to ``torch.float16``.
        kv_data_type : Optional[Union[str, torch.dtype]]
            The data type of the key/value tensor. If ``None``, will be set to ``q_data_type``.
        o_data_type : Optional[Union[str, torch.dtype]]
            The data type of the output tensor. If ``None``, will be set to ``q_data_type``.
        data_type : Optional[Union[str, torch.dtype]]
            Deprecated alias — sets both ``q_data_type`` and ``kv_data_type`` when
            they are not provided explicitly.
        sm_scale : Optional[float]
            Softmax scale. If ``None``, defaults to ``1 / sqrt(head_dim)``.
        rope_scale : Optional[float]
            Scale factor applied during RoPE interpolation. Defaults to ``1.0`` when ``None``.
        rope_theta : Optional[float]
            Base value for the RoPE frequencies. Defaults to ``1e4`` when ``None``.
        block_tables : Optional[torch.Tensor]
            Unused by this method; accepted for signature compatibility with :meth:`plan`.
        seq_lens : Optional[torch.Tensor]
            A uint32 1D tensor indicating the kv sequence length of each prompt,
            shape: ``[batch_size]``.
        fixed_split_size : Optional[int]
            The fixed split size for FA2 split-kv decode, in pages.
        disable_split_kv : bool
            Whether to disable split-KV on the ``fa2`` tensor-core path.
            Defaults to ``False``. CUDA-core decode raises ``ValueError``
            when this is ``True``.
        q_len_per_req : int
            The number of query tokens per request. Defaults to ``1``.
        is_causal : Optional[bool]
            Whether the mask is causal within each request block, as in :meth:`plan`.
            Defaults to ``None``, which derives it from ``q_len_per_req > 1``. Values
            that differ from that default are not supported by this wrapper, except
            under ``batch_invariant=True``, where ``is_causal=False`` with
            ``q_len_per_req > 1`` sizes the non-causal batch-invariant class and a
            single token per request is the causal class either way.
        split_kv_headroom : int
            The ``split_kv_headroom`` of :meth:`plan`, with the same validation; pass the same value as to
            :meth:`plan`. With ``S > 0`` the float size covers the split partial outputs: ``num_qo_heads *
            ceil(P * cta_tile_q / (num_qo_heads / num_kv_heads)) * (head_dim + 1) * 4`` bytes for ``P`` padded
            work items, a whole query tile each (``cta_tile_q`` is 16 for single-token decode with up to 16
            query heads per KV head). Under CUDA graphs ``P`` is ``max(2 * num_SMs / num_kv_heads,
            num_query_tiles + S)`` for every plan of a batch size. Without them ``P`` is the number of work
            items, which depends on the KV lengths (a plan that splits nothing needs no float workspace) and
            never exceeds that bound, so the size a ``use_cuda_graph=True`` wrapper reports for the largest
            batch size and ``q_len_per_req`` you will plan covers every plan. Defaults to ``0``.

        Returns
        -------
        Tuple[int, int]
            ``(float_workspace_size, int_workspace_size)`` in bytes.

        Example
        -------
        >>> float_bytes, int_bytes = wrapper.workspace_size(...)
        >>> wrapper.reset_workspace_buffer(
        ...     torch.empty(float_bytes, dtype=torch.uint8, device="cuda"),
        ...     torch.empty(int_bytes, dtype=torch.uint8, device="cuda"),
        ... )
        >>> wrapper.plan(...)
        """
        split_kv_headroom = _check_split_kv_headroom(split_kv_headroom, self)
        if self._batch_invariant is not None:
            return self._batch_invariant.workspace_bytes(
                None,
                indptr,
                last_page_len,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                window_left,
                q_len_per_req,
                causal=_batch_invariant_decode_causal(q_len_per_req, is_causal),
                kv_data_type=kv_data_type if kv_data_type is not None else data_type,
            ), 0
        if is_causal is not None and is_causal != (q_len_per_req > 1):
            raise NotImplementedError(
                f"backend={self._backend!r} derives the decode mask from "
                "q_len_per_req; an explicit is_causal override is not supported"
            )
        _check_workspace_buffer_alignment(
            self._float_workspace_buffer, "float_workspace_buffer"
        )
        user_block_tables = block_tables is not None
        del block_tables, rope_scale, rope_theta, sm_scale
        backend = self._backend
        batch_size = len(last_page_len)
        if logits_soft_cap is None:
            logits_soft_cap = 0.0
        if data_type is not None:
            if q_data_type is None:
                q_data_type = data_type
            if kv_data_type is None:
                kv_data_type = data_type
        q_data_type = canonicalize_torch_dtype(q_data_type)
        if kv_data_type is None:
            kv_data_type = q_data_type
        kv_data_type = canonicalize_torch_dtype(kv_data_type)
        if o_data_type is None:
            o_data_type = q_data_type
        o_data_type = canonicalize_torch_dtype(o_data_type)

        if self._auto_prefers_cudnn(
            q_data_type,
            kv_data_type,
            o_data_type,
            head_dim,
            num_qo_heads,
            num_kv_heads,
            batch_size,
            page_size,
            pos_encoding_mode,
            window_left,
            logits_soft_cap,
            q_len_per_req,
            user_block_tables=user_block_tables,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
        ):
            backend = "cudnn"
        if backend in ("cute-dsl", "trtllm-gen", "cudnn", "cutile"):
            raise NotImplementedError(
                f"workspace_size is not available for decode backend {backend!r}"
            )

        if disable_split_kv and not self.use_tensor_cores:
            raise ValueError(
                "disable_split_kv is not supported by CUDA-core decode; "
                "use use_tensor_cores=True with backend='fa2'."
            )
        if split_kv_headroom and not self.use_tensor_cores:
            raise ValueError(_SPLIT_KV_HEADROOM_CUDA_CORE)
        if (
            _split_kv_headroom_for_fa2_plan(
                split_kv_headroom, kv_data_type, self.device
            )
            and not disable_split_kv
            and (fixed_split_size is None or fixed_split_size <= 0)
            and head_dim not in _SPLIT_KV_MERGE_HEAD_DIMS
            and backend in ("auto", "fa2")
            and (self._jit_module is None or backend == "fa2")
        ):
            raise ValueError(_split_kv_headroom_head_dim_error(head_dim))

        if fixed_split_size is not None and not self.use_tensor_cores:
            raise ValueError(
                "fixed_split_size is only supported by tensor core decode for now."
            )
        if fixed_split_size is None:
            fixed_split_size = -1
        if self.is_cuda_graph_enabled:
            if batch_size != self._fixed_batch_size:
                raise ValueError(
                    "The batch size should be fixed in cudagraph mode, the runtime batch size {} "
                    " mismatches the batch size set during initialization {}".format(
                        batch_size, self._fixed_batch_size
                    )
                )
            if len(indices) > len(self._paged_kv_indices_buf):
                raise ValueError(
                    "The size of indices should be less than or equal to the allocated buffer"
                )

        # Normalized like plan(): the native size query reads raw pointers (#5260).
        indptr = indptr.contiguous()
        last_page_len = last_page_len.contiguous()
        if seq_lens is not None:
            seq_lens = seq_lens.contiguous()

        indptr_host = indptr.to("cpu")
        last_page_len_host = last_page_len.to("cpu")
        if seq_lens is None:
            kv_lens_arr_host = get_seq_lens(indptr_host, last_page_len_host, page_size)
        else:
            kv_lens_arr_host = seq_lens.cpu().to(torch.int32)
        if _is_xqa_mtp_decode_supported(
            self.device,
            self._requested_backend,
            self.use_tensor_cores,
            q_len_per_req,
            q_data_type,
            kv_data_type,
            head_dim,
            page_size,
            pos_encoding_mode,
            logits_soft_cap,
            fixed_split_size,
            self._jit_module is not None,
            uses_cudnn=backend == "cudnn",
            disable_split_kv=disable_split_kv,
            o_data_type=o_data_type,
        ) and _xqa_mtp_decode_has_measured_shape(
            device=self.device,
            backend=self._requested_backend,
            kv_layout=self._kv_layout,
            use_cuda_graph=self.is_cuda_graph_enabled,
            batch_size=batch_size,
            q_len_per_req=q_len_per_req,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            head_dim=head_dim,
            page_size=page_size,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            kv_lens_arr_host=kv_lens_arr_host,
            window_left=window_left,
        ):
            raise NotImplementedError(
                "workspace_size is not available for XQA MTP plans; "
                "FA2 workspace sizes do not cover XQA requirements."
            )
        if q_len_per_req > 1:
            min_kv_len = int(kv_lens_arr_host.min())
            if min_kv_len < q_len_per_req:
                raise ValueError(
                    f"q_len_per_req={q_len_per_req} requires kv_len >= "
                    "q_len_per_req for every request (the verified tokens "
                    "must already be appended to the KV cache), but got a "
                    f"request with kv_len={min_kv_len}: its earlier rows "
                    "would attend to an empty KV range."
                )

        if self.use_tensor_cores:
            if self._jit_module is not None:
                module = self._jit_module
            else:
                if backend == "auto":
                    if {
                        torch.float8_e4m3fn,
                        torch.float8_e5m2,
                    } & {q_data_type, kv_data_type}:
                        backend = determine_attention_backend(
                            self.device,
                            PosEncodingMode[pos_encoding_mode].value,
                            False,  # use_fp16_qk_reductions
                            False,  # use_custom_mask
                            q_data_type,
                            kv_data_type,
                        )
                    else:
                        backend = "fa2"
                if q_len_per_req > 1 and backend == "fa3":
                    raise NotImplementedError(
                        "q_len_per_req > 1 is currently only supported on the "
                        "fa2 tensor-core backend."
                    )
                module = get_batch_prefill_module(
                    backend,
                    q_data_type,
                    kv_data_type,
                    o_data_type,
                    indptr.dtype,
                    head_dim,
                    head_dim,
                    PosEncodingMode[pos_encoding_mode].value,
                    window_left != -1,
                    logits_soft_cap > 0,
                    False,
                )
            qo_indptr_host = _get_range_buf(batch_size + 1, "cpu")
            # Multi-token requests are causal within each request's block;
            # DFlash-style non-causal multi-token is not wired up yet.
            is_causal = q_len_per_req > 1
            if q_len_per_req > 1:
                qo_indptr_host = qo_indptr_host * q_len_per_req
            args = [
                self._float_workspace_buffer,
                qo_indptr_host,
                indptr_host,
                kv_lens_arr_host,
                batch_size * q_len_per_req,  # total_num_rows
                batch_size,
                num_qo_heads,
                num_kv_heads,
                page_size,
                self.is_cuda_graph_enabled,
                head_dim,
                head_dim,
                is_causal,  # causal
                window_left,
            ]
            if backend == "fa2":
                args.append(fixed_split_size)
                args.append(disable_split_kv)
                args.append(0)  # num_colocated_ctas
                args.append(q_len_per_req)  # uniform_q_len
                args.append(True)  # fixed_uniform_q_len
                args.append(
                    _split_kv_headroom_for_fa2_plan(
                        split_kv_headroom, kv_data_type, self.device
                    )
                )  # split_kv_headroom
        else:
            if self._jit_module is not None:
                module = self._jit_module
            else:
                module = get_batch_decode_module(
                    q_data_type,
                    kv_data_type,
                    o_data_type,
                    indptr.dtype,
                    head_dim,
                    head_dim,
                    PosEncodingMode[pos_encoding_mode].value,
                    window_left != -1,
                    logits_soft_cap > 0,
                )
            args = [
                self._float_workspace_buffer,
                indptr_host,
                batch_size,
                num_qo_heads,
                num_kv_heads,
                page_size,
                self.is_cuda_graph_enabled,
                window_left,
                logits_soft_cap,
                head_dim,
                head_dim,
                torch.empty(0, dtype=q_data_type),
                torch.empty(0, dtype=kv_data_type),
            ]
        if module.workspace_size is None:
            raise NotImplementedError(
                f"workspace_size is not available for decode backend {backend!r}"
            )
        float_workspace_size, int_workspace_size = module.workspace_size(*args)
        return int(float_workspace_size), int(int_workspace_size)

    @flashinfer_api(trace=gqa_paged_decode_plan_trace)
    def plan(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *deprecated_positional_args: Any,
        **kwargs: Any,
    ) -> None:
        r"""Plan batch decode for given problem specification.

        Parameters
        ----------
        indptr : torch.Tensor
            The indptr of the paged kv cache, shape: ``[batch_size + 1]``, dtype: ``torch.int32``
        indices : torch.Tensor
            The page indices of the paged kv cache, shape: ``[indptr[-1]]``, dtype: ``torch.int32``
        last_page_len : torch.Tensor
            The number of entries in the last page of each request in the paged kv
            cache, shape: ``[batch_size]``, dtype: ``torch.int32``
        num_qo_heads : int
            The number of query/output heads
        num_kv_heads : int
            The number of key/value heads
        head_dim : int
            The dimension of the heads
        page_size : int
            The page size of the paged kv cache
        pos_encoding_mode : str
            The position encoding applied inside attention kernels, could be
            ``NONE``/``ROPE_LLAMA`` (LLAMA style rotary embedding) /``ALIBI``.
            Defaults to ``NONE``.
        window_left : int
            The left (inclusive) window size for the attention window, when set to ``-1``, the window
            size will be set to the full length of the sequence. Defaults to ``-1``.
        window_right : int
            The right (inclusive) window size for the attention window.
            ``-1`` disables the right bound. Defaults to ``0``. Currently ``window_right != 0``
            only supported by the ``cute-dsl`` backend.
        logits_soft_cap : Optional[float]
            The attention logits soft capping value (used in Gemini, Grok and Gemma-2, etc.), if not
            provided, will be set to ``0``. If greater than 0, the logits will be capped according to
            formula:
            :math:`\texttt{logits_soft_cap} \times \mathrm{tanh}(x / \texttt{logits_soft_cap})`,
            where :math:`x` is the input logits.
        q_data_type : Optional[Union[str, torch.dtype]]
            The data type of the query tensor, defaults torch.float16.
        kv_data_type : Optional[Union[str, torch.dtype]]
            The data type of the key/value tensor. If None, will be set to
            ``q_data_type``. Defaults to ``None``.
        o_data_type : Optional[Union[str, torch.dtype]]
            The data type of the output tensor. If None, will be set to :attr:`q_data_type`.
            For FP8 inputs, this should typically be set to torch.float16 or torch.bfloat16.
        data_type: Optional[Union[str, torch.dtype]]
            The data type of both the query and key/value tensors. Defaults to torch.float16.
            data_type is deprecated, please use q_data_type and kv_data_type instead.
        sm_scale : Optional[float]
            Softmax scale.  If ``None``, defaults to ``1 / sqrt(head_dim)``.  Cached on
            the wrapper and reused at :meth:`run` time.
        rope_scale : Optional[float]
            Scale factor applied during RoPE interpolation.  Only consulted when
            ``pos_encoding_mode != "NONE"``.  Defaults to ``1.0`` when ``None``.
        rope_theta : Optional[float]
            Base value for the RoPE frequencies.  Only consulted when
            ``pos_encoding_mode != "NONE"``.  Defaults to ``1e4`` when ``None``.
        non_blocking : bool
            Whether to copy the input tensors to the device asynchronously, defaults to ``True``.
        seq_lens: Optional[torch.Tensor]
            A uint32 1D tensor indicating the kv sequence length of each prompt. shape: ``[batch_size]``.
        block_tables: Optional[torch.Tensor]
            A uint32 2D tensor indicating the block table of each prompt. shape: ``[batch_size, max_num_blocks_per_seq]``.
        fixed_split_size : Optional[int],
            The fixed split size for FA2 split-kv decode, in pages. Only supported by tensor core decode for now.
            Recommend setting to the average sequence length of your workload.
            When enabled for FA2, will lead to deterministic softmax score reduction in the merge_states kernel, and therefore
            batch-size invariant outputs. See https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
            Note that compatibility with CUDA graph is NOT guaranteed, as even when bs is fixed, kv seq len can change
            and lead to a varied number of launched CTAs.
        disable_split_kv : bool,
            Whether to disable split-KV on the ``fa2`` tensor-core or
            ``cute-dsl`` backend. Defaults to ``False``. CUDA-core decode
            raises ``ValueError`` when this is ``True``. The ``cutile``
            backend currently ignores this flag.
        split_kv_headroom : int
            Only for the ``fa2`` tensor-core path. The planner splits a request's KV into chunks while the
            number of work items per KV head stays within a budget of ``2 * num_SMs / num_kv_heads``; once a
            batch has more query tiles than that, no request is split, so a long request decoded together with
            many short ones is read by a single CTA per head and sets the duration of the call. With
            ``split_kv_headroom = S > 0`` the budget becomes ``max(2 * num_SMs / num_kv_heads, num_query_tiles +
            S)`` and the planner picks one KV chunk length for the batch so that its work items fit it: when
            ``num_query_tiles + S`` exceeds the default budget, at most ``S`` extra work items per KV head go to
            the requests longer than the chunk; otherwise the batch plans as with ``S = 0``. The budget depends
            only on the number of query tiles, so the grid of a CUDA graph stays the same across plans. Under
            ``use_cuda_graph`` every plan of the graph then writes partial outputs and runs the merge kernel, also
            when no request is split, and the headroom the planner takes (``0`` when ``disable_split_kv`` is
            ``True`` or ``fixed_split_size > 0``) is part of the frozen shape: a later :meth:`plan` or
            :func:`fast_decode_plan` that changes it, through another value (leaving it out passes ``0``) or
            another ``disable_split_kv`` or ``fixed_split_size``, raises ``ValueError``. The partial outputs take float workspace
            for every padded work item, a whole query tile each (for single-token decode with up to 16 query
            heads per KV head 16 packed rows, i.e. 16 times what a work item writes with one query head per KV
            head), so the need grows with the batch; see :meth:`workspace_size` for sizing. Which chunks a
            request gets, and so the bits of its output, depend on the other requests of the batch; use
            ``fixed_split_size``, ``disable_split_kv`` or ``batch_invariant=True`` where that matters. Ignored
            when ``fixed_split_size > 0`` or ``disable_split_kv`` is ``True``, for an NVFP4 KV cache on SM120
            and SM121 (where the prefill wrappers disable split-KV of NVFP4), and wherever another kernel serves
            the plan: a backend other than ``fa2``, including the one ``"auto"`` resolves to, or the XQA path
            for ``q_len_per_req > 1``, together with the FA2 plan it keeps for calls XQA cannot serve. It does
            not change which kernel is chosen. ``ValueError`` is raised when it is not ``0`` with CUDA-core
            decode (whose own split planner does not take it), with ``batch_invariant=True``, or where the fa2
            planner would take it with a head dim the split-KV merge kernel lacks (it has 64, 128, 256 and 512).
            Defaults to ``0``, which plans exactly as without it.
        q_len_per_req : int
            The number of query tokens per request. Defaults to ``1``. This
            must be set at :meth:`plan` time to enable the XQA MTP decode fast
            path; setting it only at :meth:`run` time will not enable that
            path.
            ``q_len_per_req > 1`` is currently supported on the fa2
            tensor-core backend (and natively by trtllm-gen/cute-dsl).
            In CUDA graph mode, an auto-built XQA block table keeps its
            initial capacity. Pass ``block_tables`` sized for the longest
            sequence the graph will see if the page count will grow.
            Under ``use_cuda_graph``, this value is part of the frozen
            shape (like the batch size): once the wrapper has been
            planned, re-planning with a different value raises.
        is_causal : Optional[bool]
            Whether the mask is causal within each request block. Defaults to ``None``,
            which derives it from ``q_len_per_req > 1``. Values that differ from
            that default are not supported by this wrapper, except under
            ``batch_invariant=True``, where ``is_causal=False`` with ``q_len_per_req > 1``
            runs the non-causal batch-invariant class (every token sees its request's
            whole key range) and a single token per request is the causal class either way.
        use_token_head_sf : bool
            Whether the FP8 KV cache uses the per-(token, head) scale layout: a separate
            ``float32`` scale tensor (passed via ``kv_cache_sf`` in :meth:`run`) dequantizes
            the KV cache inside the kernel. When enabled, the KV cache is FP8 (``e4m3``/
            ``e5m2``) with standard layout (last dim ``head_dim``), ``q`` must be ``fp16``
            (or ``bf16`` on SM80+), and the ``fa2`` tensor-core backend is forced.
            Defaults to ``False``.
        v_sf_swizzled : bool
            Keyword-only, read under ``batch_invariant=True`` with a packed NVFP4 KV cache (``kv_data_type=torch.uint8``): the
            layout of the V block scales that :meth:`run` receives in ``kv_cache_sf``. ``False`` (default): linear, what
            :func:`flashinfer.page.nvfp4_quantize_append_paged_kv_cache` writes. ``True``: TRT-LLM's 4-token interleaved
            layout (what the ``trtllm-gen`` backend reads, and what serving engines write for it); ``page_size`` must then be
            a multiple of four. The K block scales are linear in both. The layout cannot be detected from the tensors, so
            the caller must state it: scales read in the other layout give wrong outputs with no error. Without
            ``batch_invariant=True`` the layout is fixed by the backend and ``True`` raises ``ValueError``.
        has_sinks : Optional[bool]
            Keyword-only, for ``batch_invariant=True``, where a run with attention sinks and
            a run without are different members of the class (different bits and receipts).
            Declares whether every :meth:`run` of this plan is given sinks
            (``run(..., sinks=)``): ``True`` makes a run without
            sinks raise :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`,
            ``False`` a run with sinks. Defaults to ``None``: each run decides by whether
            sinks are given. The check is made in Python at :meth:`run`, so a captured CUDA
            graph is unaffected, and a new :meth:`plan` replaces the declaration. Without
            ``batch_invariant=True`` a value other than ``None`` raises ``ValueError``.
        Note
        ----
        The :meth:`plan` method should be called before any :meth:`run` or
        :meth:`run_return_lse` calls, auxiliary data structures will be created
        during this call and cached for multiple run calls.

        The ``num_qo_heads`` must be a multiple of ``num_kv_heads``. If ``num_qo_heads``
        is not equal to ``num_kv_heads``, the function will use
        `grouped query attention <https://arxiv.org/abs/2305.13245>`_.

        The :meth:`plan` method cannot be used in Cuda Graph or in ``torch.compile``.

        Optional arguments after ``page_size`` are accepted positionally for
        backward compatibility, but that calling convention is deprecated and
        scheduled for removal in a future release. Pass them by keyword instead.
        ``window_right`` is keyword-only.
        """
        if not deprecated_positional_args:
            return self._plan_impl(
                indptr,
                indices,
                last_page_len,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                **kwargs,
            )

        plan_kwargs = _merge_deprecated_plan_kwargs(
            "BatchDecodeWithPagedKVCacheWrapper",
            deprecated_positional_args,
            _BATCH_DECODE_PLAN_LEGACY_POS_ARGS,
            kwargs,
        )
        _warn_deprecated_plan_positional_args("BatchDecodeWithPagedKVCacheWrapper")
        return self._plan_impl(
            indptr,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            **plan_kwargs,
        )

    def _plan_batch_invariant(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *,
        pos_encoding_mode: str,
        window_left: int,
        logits_soft_cap: Optional[float],
        q_data_type: Optional[Union[str, torch.dtype]],
        kv_data_type: Optional[Union[str, torch.dtype]],
        o_data_type: Optional[Union[str, torch.dtype]],
        data_type: Optional[Union[str, torch.dtype]],
        sm_scale: Optional[float],
        rope_scale: Optional[float],
        rope_theta: Optional[float],
        non_blocking: bool,
        seq_lens: Optional[torch.Tensor],
        fixed_split_size: Optional[int],
        disable_split_kv: bool,
        q_len_per_req: int,
        use_token_head_sf: bool = False,
        indptr_host: Optional[torch.Tensor] = None,
        fast: bool = False,
        has_sinks: Optional[bool] = None,
        block_tables: Optional[torch.Tensor] = None,
        v_sf_swizzled: bool = False,
        keep_format: bool = False,
        causal: Optional[bool],
    ) -> None:
        """``plan()`` of the batch-invariant class; ``fast`` is the replan of :func:`fast_decode_plan`. ``causal``: the mask
        mode (no default: ``plan()`` derives it from ``q_len_per_req`` and ``is_causal``); ``None`` is only for the fast
        replan, which has no such argument and keeps the mode of the wrapper's last plan. ``keep_format`` is
        likewise the fast replan's: it has no ``use_token_head_sf`` / ``v_sf_swizzled`` and keeps those of the wrapper's
        last plan."""
        assert self._batch_invariant is not None
        self._batch_invariant.plan(
            qo_indptr=None,
            kv_indptr=indptr,
            kv_indices=indices,
            kv_last_page_len=last_page_len,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            head_dim_vo=None,
            page_size=page_size,
            causal=causal,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            pos_encoding_mode=pos_encoding_mode,
            q_data_type=q_data_type if q_data_type is not None else data_type,
            kv_data_type=kv_data_type if kv_data_type is not None else data_type,
            o_data_type=o_data_type,
            sm_scale=sm_scale,
            q_len_per_req=q_len_per_req,
            non_blocking=non_blocking,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
            use_token_head_sf=use_token_head_sf,
            rope_scale=rope_scale,
            rope_theta=rope_theta,
            seq_lens=seq_lens,
            block_tables=block_tables,
            kv_indptr_host=indptr_host,
            fast=fast,
            keep_format=keep_format,
            v_sf_swizzled=v_sf_swizzled,
            has_sinks=has_sinks,
        )
        self._batch_size = len(indptr) - 1
        self._num_qo_heads = num_qo_heads
        self._num_kv_heads = num_kv_heads
        self._cached_q_data_type = q_data_type
        self._cached_kv_data_type = kv_data_type
        self._window_left = window_left
        self._q_len_per_req = q_len_per_req
        self._sm_scale = sm_scale
        self._pos_encoding_mode = pos_encoding_mode
        # the state the regular plans leave: callers compare it with their own settings
        self._logits_soft_cap = 0.0 if logits_soft_cap is None else logits_soft_cap
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta

    @_keep_route_on_failure
    def _plan_impl(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *,
        pos_encoding_mode: str = "NONE",
        window_left: int = -1,
        window_right: int = 0,
        logits_soft_cap: Optional[float] = None,
        q_data_type: Optional[Union[str, torch.dtype]] = "float16",
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Optional[Union[str, torch.dtype]] = None,
        data_type: Optional[Union[str, torch.dtype]] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        non_blocking: bool = True,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        q_len_per_req: int = 1,
        is_causal: Optional[bool] = None,
        use_token_head_sf: bool = False,
        v_sf_swizzled: bool = False,
        has_sinks: Optional[bool] = None,
        split_kv_headroom: int = 0,
    ) -> None:
        """Shared plan() implementation for the paged-decode wrapper across backends."""
        split_kv_headroom = _check_split_kv_headroom(split_kv_headroom, self)
        frozen_split_kv_headroom = _frozen_split_kv_headroom(
            split_kv_headroom, disable_split_kv, fixed_split_size
        )
        if v_sf_swizzled and self._batch_invariant is None:
            raise ValueError(
                "v_sf_swizzled is an option of batch_invariant=True; the regular backends fix the layout of the NVFP4 V "
                "block scales (fa2: linear, trtllm-gen: the 4-token interleaved layout)"
            )
        _check_workspace_buffer_alignment(
            self._float_workspace_buffer, "float_workspace_buffer"
        )
        _check_workspace_buffer_alignment(
            self._int_workspace_buffer, "int_workspace_buffer"
        )
        self._workspace_size = (
            self._float_workspace_buffer.numel()
            * self._float_workspace_buffer.element_size()
        )

        if self._batch_invariant is not None:
            # the class's own checks run in the delegate; the arguments it does not take are refused there, before the plan
            # (seq_lens / block_tables are accepted when they restate the page table)
            self._batch_invariant.refuse(window_right=window_right)
            causal = _batch_invariant_decode_causal(q_len_per_req, is_causal)
            self._plan_batch_invariant(
                indptr,
                indices,
                last_page_len,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                pos_encoding_mode=pos_encoding_mode,
                window_left=window_left,
                logits_soft_cap=logits_soft_cap,
                q_data_type=q_data_type,
                kv_data_type=kv_data_type,
                o_data_type=o_data_type,
                data_type=data_type,
                sm_scale=sm_scale,
                rope_scale=rope_scale,
                rope_theta=rope_theta,
                non_blocking=non_blocking,
                seq_lens=seq_lens,
                block_tables=block_tables,
                fixed_split_size=fixed_split_size,
                disable_split_kv=disable_split_kv,
                q_len_per_req=q_len_per_req,
                use_token_head_sf=use_token_head_sf,
                has_sinks=has_sinks,
                causal=causal,
                v_sf_swizzled=v_sf_swizzled,
            )
            return
        check_has_sinks_undeclared(has_sinks)

        # Normalized: the planner and kernels read these as raw pointers (#5260).
        indptr = indptr.contiguous()
        indices = indices.contiguous()
        last_page_len = last_page_len.contiguous()
        if seq_lens is not None:
            seq_lens = seq_lens.contiguous()

        batch_size = len(last_page_len)
        if logits_soft_cap is None:
            logits_soft_cap = 0.0

        if data_type is not None:
            if q_data_type is None:
                q_data_type = data_type
            if kv_data_type is None:
                kv_data_type = data_type

        q_data_type = canonicalize_torch_dtype(q_data_type)
        if kv_data_type is None:
            kv_data_type = q_data_type
        kv_data_type = canonicalize_torch_dtype(kv_data_type)
        if o_data_type is None:
            o_data_type = q_data_type
        o_data_type = canonicalize_torch_dtype(o_data_type)

        if use_token_head_sf:
            if kv_data_type not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(
                    f"use_token_head_sf requires fp8 KV dtype, got {kv_data_type}"
                )
            if q_data_type not in (torch.float16, torch.bfloat16):
                raise ValueError(
                    f"use_token_head_sf requires fp16/bf16 Q dtype, got {q_data_type}"
                )
            if get_compute_capability(self.device)[0] < 8:
                if q_data_type != torch.float16:
                    raise ValueError(
                        "use_token_head_sf on SM75 only supports fp16 Q dtype"
                    )
            # Decode requires head_dim_qk == head_dim_vo, so K and V share one head_dim;
            # any 16-multiple is supported.
            if head_dim % 16 != 0:
                raise ValueError(
                    f"use_token_head_sf requires head_dim to be a multiple of 16, got {head_dim}"
                )
            # Key off the originally requested backend, not self._backend (which a prior
            # "auto" plan may have resolved to a non-fa2 backend).
            if self._requested_backend == "auto":
                self._backend = "fa2"
            elif self._requested_backend != "fa2":
                raise ValueError(
                    f"use_token_head_sf requires backend='fa2', got {self._requested_backend!r}"
                )
            # The custom-JIT-module path (jit_args) is built without the token-head-scale
            # flag (the decode wrapper takes no jit_kwargs), so its run() would pass None
            # for the required K/V scale tensors. Reject it rather than silently misroute.
            if self._jit_module is not None:
                raise ValueError(
                    "use_token_head_sf is not supported with a custom JIT module "
                    "(jit_args); use the standard fa2 tensor-core path instead"
                )
            # The CUDA-core decode path has no token-head-scale support; route to the
            # tensor-core (fa2 prefill) path, which reuses the prefill kernel and reads
            # the scale from the separate tensor.
            self._use_tensor_cores = True
            # __init__ only allocates the CUDA-graph qo_indptr buffer when use_tensor_cores was
            # set at construction; forcing tensor-core here requires it, so allocate lazily.
            if self._use_cuda_graph and not hasattr(self, "_qo_indptr_buf"):
                self._qo_indptr_buf = torch.arange(
                    self._fixed_batch_size + 1,
                    dtype=torch.int32,
                    device=self.device,
                )
        self._use_token_head_sf = use_token_head_sf

        # backend="auto" may resolve to cudnn; decided per plan() so that the
        # q_len_per_req / buffer checks below already know the path.
        cudnn_auto = self._auto_prefers_cudnn(
            q_data_type,
            kv_data_type,
            o_data_type,
            head_dim,
            num_qo_heads,
            num_kv_heads,
            batch_size,
            page_size,
            pos_encoding_mode,
            window_left,
            logits_soft_cap,
            q_len_per_req,
            user_block_tables=block_tables is not None,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
        )
        cuda_core_decode = (
            not self.use_tensor_cores
            and not (self._backend == "cudnn" or cudnn_auto)
            and self._backend != "cutile"
        )
        if disable_split_kv and cuda_core_decode:
            raise ValueError(
                "disable_split_kv is not supported by CUDA-core decode; "
                "use use_tensor_cores=True with backend='fa2'."
            )
        if split_kv_headroom and cuda_core_decode:
            raise ValueError(_SPLIT_KV_HEADROOM_CUDA_CORE)
        if (
            _split_kv_headroom_for_fa2_plan(
                split_kv_headroom, kv_data_type, self.device
            )
            and not disable_split_kv
            and (fixed_split_size is None or fixed_split_size <= 0)
            and head_dim not in _SPLIT_KV_MERGE_HEAD_DIMS
            and self.use_tensor_cores
            and not (self._backend == "cudnn" or cudnn_auto)
            and self._backend in ("auto", "fa2")
            and (self._jit_module is None or self._backend == "fa2")
        ):
            raise ValueError(_split_kv_headroom_head_dim_error(head_dim))
        if self.is_cuda_graph_enabled:
            # The resolved backend is part of the frozen CUDA-graph shape: a
            # captured graph replays the kernels it was captured with, and
            # those read the metadata buffers of one path only.
            if (
                self._cudnn_auto_frozen is not None
                and self._cudnn_auto_frozen != cudnn_auto
            ):
                raise ValueError(
                    "backend='auto' is part of the frozen cudagraph shape: this "
                    "wrapper was first planned on "
                    f"{'cudnn' if self._cudnn_auto_frozen else 'the fa2 path'} and "
                    f"this plan resolves to {'cudnn' if cudnn_auto else 'the fa2 path'}; "
                    "keep block_tables, dtypes, window and q_len_per_req the same "
                    "across plans, or use a separate wrapper."
                )
        # The graph route freezes at the end of the first plan that succeeds.
        self._cudnn_auto = cudnn_auto
        if window_right != 0 and self._backend != "cute-dsl":
            raise NotImplementedError(
                "BatchDecodeWithPagedKVCacheWrapper only supports window_right != 0 "
                "with backend='cute-dsl'"
            )
        indptr_host = indptr.to("cpu")
        last_page_len_host = last_page_len.to("cpu")
        if seq_lens is None:
            kv_lens_arr_host = get_seq_lens(indptr_host, last_page_len_host, page_size)
        else:
            kv_lens_arr_host = seq_lens.cpu().to(torch.int32)
        if self._uses_cudnn:
            # Before any shared page buffer or cached dtype changes.
            self._check_cudnn_plan(
                batch_size,
                page_size,
                kv_lens_arr_host,
                block_tables,
                q_data_type,
                kv_data_type,
                o_data_type,
                pos_encoding_mode,
                logits_soft_cap,
            )

        if q_len_per_req < 1:
            raise ValueError(f"q_len_per_req must be >= 1, got {q_len_per_req}")
        if is_causal is None:
            is_causal = q_len_per_req > 1
        elif is_causal != (q_len_per_req > 1):
            raise NotImplementedError(
                f"backend={self._backend!r} derives the decode mask from "
                "q_len_per_req; an explicit is_causal override is not supported"
            )
        qo_indptr_host = _get_range_buf(batch_size + 1, "cpu")
        if q_len_per_req > 1:
            if not self.use_tensor_cores and not self._uses_cudnn:
                raise ValueError(
                    "q_len_per_req > 1 requires tensor-core decode "
                    "(use_tensor_cores=True or the trtllm-gen/cute-dsl/cudnn backend)."
                )
            qo_indptr_host = qo_indptr_host * q_len_per_req
        if self.is_cuda_graph_enabled:
            frozen_q_len = getattr(self, "_q_len_per_req", None)
            if frozen_q_len is not None and frozen_q_len != q_len_per_req:
                raise ValueError(
                    "q_len_per_req is part of the frozen cudagraph shape: "
                    f"this wrapper was planned with {frozen_q_len}, got "
                    f"{q_len_per_req}. Use a separate wrapper per q_len_per_req."
                )
            frozen_headroom = getattr(self, "_split_kv_headroom", None)
            if (
                frozen_headroom is not None
                and frozen_headroom != frozen_split_kv_headroom
            ):
                raise ValueError(
                    _split_kv_headroom_frozen_error(
                        frozen_headroom, frozen_split_kv_headroom
                    )
                )
            if batch_size != self._fixed_batch_size:
                raise ValueError(
                    "The batch size should be fixed in cudagraph mode, the runtime batch size {} "
                    " mismatches the batch size set during initialization {}".format(
                        batch_size, self._fixed_batch_size
                    )
                )
            if len(indices) > len(self._paged_kv_indices_buf):
                raise ValueError(
                    "The size of indices should be less than or equal to the allocated buffer"
                )
            self._paged_kv_indptr_buf.copy_(indptr, non_blocking=non_blocking)
            self._paged_kv_last_page_len_buf.copy_(
                last_page_len, non_blocking=non_blocking
            )
            self._paged_kv_indices_buf[: len(indices)].copy_(
                indices, non_blocking=(indices.device == self.device) and non_blocking
            )
            if (
                self.use_tensor_cores
                and q_len_per_req > 1
                and self._backend in ("auto", "fa2")
            ):
                # "auto" is unresolved here; its fa3 resolution is rejected
                # later in plan()
                self._qo_indptr_buf.copy_(qo_indptr_host, non_blocking=non_blocking)
        else:
            self._paged_kv_indptr_buf = indptr.to(
                self.device, non_blocking=non_blocking
            )
            self._paged_kv_indices_buf = indices.to(
                self.device, non_blocking=non_blocking
            )
            self._paged_kv_last_page_len_buf = last_page_len.to(
                self.device, non_blocking=non_blocking
            )
            self._qo_indptr_buf = qo_indptr_host.to(
                self.device, non_blocking=non_blocking
            )

        if fixed_split_size is not None and not self.use_tensor_cores:
            raise ValueError(
                "fixed_split_size is only supported by tensor core decode for now."
            )
        if fixed_split_size is None:
            fixed_split_size = -1

        self._cached_q_data_type = q_data_type
        self._cached_kv_data_type = kv_data_type
        self._cached_o_data_type = o_data_type
        self._batch_size = batch_size
        self._num_qo_heads = num_qo_heads
        self._num_kv_heads = num_kv_heads
        self._block_tables: Optional[torch.Tensor] = block_tables
        self._user_block_tables = block_tables is not None
        self._max_kv_len: Optional[int] = None

        use_xqa_mtp_decode = _is_xqa_mtp_decode_supported(
            self.device,
            self._backend,
            self.use_tensor_cores,
            q_len_per_req,
            q_data_type,
            kv_data_type,
            head_dim,
            page_size,
            pos_encoding_mode,
            logits_soft_cap,
            fixed_split_size,
            self._jit_module is not None,
            uses_cudnn=self._uses_cudnn,
            use_token_head_sf=use_token_head_sf,
            disable_split_kv=disable_split_kv,
            o_data_type=o_data_type,
        ) and _xqa_mtp_decode_has_measured_shape(
            device=self.device,
            backend=self._requested_backend,
            kv_layout=self._kv_layout,
            use_cuda_graph=self.is_cuda_graph_enabled,
            batch_size=batch_size,
            q_len_per_req=q_len_per_req,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            head_dim=head_dim,
            page_size=page_size,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            kv_lens_arr_host=kv_lens_arr_host,
            window_left=window_left,
        )
        if self.is_cuda_graph_enabled:
            if (
                self._xqa_mtp_decode_frozen is not None
                and self._xqa_mtp_decode_frozen != use_xqa_mtp_decode
            ):
                raise ValueError(
                    "XQA MTP routing is part of the frozen cudagraph shape; "
                    "use a separate wrapper and recapture when eligibility changes."
                )
            self._xqa_mtp_decode_frozen = use_xqa_mtp_decode
        self._use_xqa_mtp_decode = use_xqa_mtp_decode
        self._xqa_mtp_q_len_per_req = q_len_per_req
        if self._use_xqa_mtp_decode:
            self._max_kv_len = int(kv_lens_arr_host.max().item())
            required_size = len(kv_lens_arr_host)
            if (
                self._kv_lens_buffer is None
                or required_size > self._kv_lens_buffer.shape[0]
            ):
                self._kv_lens_buffer = torch.empty(
                    (required_size,), dtype=torch.int32, device=self.device
                )
            self._kv_lens_buffer[:required_size].copy_(
                kv_lens_arr_host, non_blocking=non_blocking
            )
            if self._block_tables is None:
                self._block_tables = _make_block_tables_from_indptr(
                    indptr_host,
                    self._paged_kv_indices_buf,
                    batch_size,
                    self.device,
                    block_tables=self._xqa_mtp_block_tables
                    if self.is_cuda_graph_enabled
                    else None,
                )
                self._xqa_mtp_block_tables = self._block_tables
            if self._xqa_mtp_causal_mask is None or self._xqa_mtp_causal_mask.shape[
                :2
            ] != (batch_size, q_len_per_req):
                self._xqa_mtp_causal_mask = _make_xqa_mtp_causal_mask(
                    batch_size, q_len_per_req, self.device
                )
        if q_len_per_req > 1 and is_causal:
            min_kv_len = int(kv_lens_arr_host.min())
            if min_kv_len < q_len_per_req:
                raise ValueError(
                    f"q_len_per_req={q_len_per_req} requires kv_len >= "
                    "q_len_per_req for every request (the verified tokens "
                    "must already be appended to the KV cache), but got a "
                    f"request with kv_len={min_kv_len}: its earlier rows "
                    "would attend to an empty KV range."
                )
        if self._backend == "cutile":
            # Pure cuda.tile Python kernel: no C++ module to JIT. Stash the
            # per-sequence KV lengths and page size, and materialize the dense
            # block table now (at plan time) so run() is CUDA-graph-capturable --
            # reconstructing it in run() would require host .item() syncs.
            if logits_soft_cap is not None and logits_soft_cap > 0:
                raise NotImplementedError(
                    "cuTile decode backend does not support logits_soft_cap."
                )
            if window_left >= 0:
                # The kernel receives no window_left; a sliding window would be
                # silently ignored and run as full attention.
                raise NotImplementedError(
                    "cuTile decode backend does not support sliding window "
                    f"(window_left={window_left})."
                )
            if pos_encoding_mode != "NONE":
                # The kernel applies no positional encoding; anything other than
                # "NONE" would be silently dropped.
                raise NotImplementedError(
                    "cuTile decode backend does not apply position encoding "
                    f"(pos_encoding_mode must be 'NONE'); got {pos_encoding_mode!r}."
                )
            self._page_size = page_size
            self._kv_lens_arr_host = kv_lens_arr_host
            # Device copy of the per-seq KV lengths, staged once at plan time.
            # run() must not copy it H2D itself: a CPU->CUDA copy from unpinned
            # host memory is illegal during CUDA graph capture.
            self._kv_lens_device = kv_lens_arr_host.to(
                device=self.device, dtype=torch.int32
            )
            if self._block_tables is None:
                # Build a dense [batch, max_pages] block table from the CSR
                # (indptr/indices) plan state. Done here, once, outside any CUDA
                # graph capture, so run() pays no per-call host sync (mirrors the
                # trtllm-gen plan-time reconstruction below).
                blocks_per_seq = [
                    (int(seq_len) + page_size - 1) // page_size
                    for seq_len in kv_lens_arr_host
                ]
                max_num_blocks_per_seq = max(blocks_per_seq)
                self._block_tables = torch.zeros(
                    (batch_size, max_num_blocks_per_seq),
                    dtype=torch.int32,
                    device=self.device,
                )
                block_id = int(indptr_host[0].item())
                for i in range(batch_size):
                    num_blocks_needed = blocks_per_seq[i]
                    self._block_tables[i, :num_blocks_needed] = (
                        self._paged_kv_indices_buf[
                            block_id : block_id + num_blocks_needed
                        ]
                    )
                    block_id += num_blocks_needed
            self._plan_info = None
            # run() reads these; normally set after the module-build branches below.
            self._pos_encoding_mode = pos_encoding_mode
            self._window_left = window_left
            self._logits_soft_cap = logits_soft_cap
            self._sm_scale = sm_scale
            self._rope_scale = rope_scale
            self._rope_theta = rope_theta
            self._split_kv_headroom = frozen_split_kv_headroom
            self._freeze_auto_route()
            return
        if self._uses_cudnn:
            self._plan_cudnn(
                indptr_host,
                indices,
                batch_size,
                page_size,
                kv_lens_arr_host,
                q_data_type,
                kv_data_type,
                o_data_type,
                pos_encoding_mode,
                window_left,
                logits_soft_cap,
                q_len_per_req,
                non_blocking,
            )
            self._plan_info = None
            self._pos_encoding_mode = pos_encoding_mode
            self._window_left = window_left
            self._window_right = window_right
            self._logits_soft_cap = logits_soft_cap
            self._sm_scale = sm_scale
            self._rope_scale = rope_scale
            self._rope_theta = rope_theta
            self._q_len_per_req = q_len_per_req
            self._is_causal = is_causal
            self._split_kv_headroom = frozen_split_kv_headroom
            self._freeze_auto_route()
            return
        if self._backend == "cute-dsl":
            if logits_soft_cap is not None and logits_soft_cap > 0:
                raise NotImplementedError(
                    "cute-dsl decode backend does not support logits_soft_cap"
                )
            if pos_encoding_mode != "NONE":
                raise NotImplementedError(
                    f"cute-dsl decode backend does not support "
                    f"pos_encoding_mode={pos_encoding_mode!r}"
                )
            self._max_kv_len = int(kv_lens_arr_host.max().item())
            kv_splits = None
            if fixed_split_size > 0:
                fixed_split_len = fixed_split_size * page_size
                kv_splits = (self._max_kv_len + fixed_split_len - 1) // fixed_split_len
            # Stage the per-request KV lengths in the reusable device buffer
            # (same pattern as trtllm-gen) so the wrapper consumes them
            # directly without re-deriving from last_page_len.
            required_size = len(kv_lens_arr_host)
            if required_size > self._kv_lens_buffer.shape[0]:
                self._kv_lens_buffer = torch.empty(
                    (required_size,), dtype=torch.int32, device=self.device
                )
            self._kv_lens_buffer[:required_size].copy_(
                kv_lens_arr_host, non_blocking=non_blocking
            )
            self._cute_dsl_wrapper.plan(
                self._paged_kv_indptr_buf,
                self._paged_kv_indices_buf,
                self._kv_lens_buffer[:required_size],
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                page_size=page_size,
                q_data_type=q_data_type,
                kv_data_type=kv_data_type,
                o_data_type=o_data_type,
                sm_scale=sm_scale,
                kv_splits=kv_splits,
                reduction="none" if disable_split_kv else "auto",
                q_len_per_req=q_len_per_req,
                window_left=(None if window_left < 0 else window_left),
                window_right=(None if window_right < 0 else window_right),
                max_kv_len=self._max_kv_len,
                non_blocking=non_blocking,
            )
        elif self._backend == "trtllm-gen":
            assert logits_soft_cap == 0.0
            self._max_kv_len = kv_lens_arr_host.max().item()
            # Allocated once per plan and reused across run() launches. The
            # trtllm-gen kernel self-resets the counters at the end of each
            # launch, so no per-launch re-zeroing is needed.
            self._trtllm_gen_multi_ctas_kv_counter_buffer = (
                _get_trtllm_gen_multi_ctas_kv_counter_buffer(
                    batch_size,
                    num_qo_heads,
                    get_device_sm_count(self.device),
                    self.device,
                )
            )
            required_size = len(kv_lens_arr_host)
            if required_size > self._kv_lens_buffer.shape[0]:
                self._kv_lens_buffer = torch.empty(
                    (required_size,), dtype=torch.int32, device=self.device
                )
            self._kv_lens_buffer[:required_size].copy_(
                kv_lens_arr_host, non_blocking=non_blocking
            )
            if self._block_tables is None:
                self._block_tables = _make_block_tables_from_indptr(
                    indptr_host, self._paged_kv_indices_buf, batch_size, self.device
                )
            self._cached_module = get_trtllm_gen_decode_module(
                q_data_type,
                kv_data_type,
                o_data_type,
                indptr.dtype,
                head_dim,
                head_dim,
                PosEncodingMode[pos_encoding_mode].value,
                window_left >= 0,  # use_sliding_window
                logits_soft_cap > 0,  # use_logits_soft_cap
                False,  # use_fp16_qk_reduction
            )
            self._plan_info = self._cached_module.plan()  # None
        elif self.use_tensor_cores:
            self._max_kv_len = kv_lens_arr_host.max().item()
            if self._jit_module is not None:
                self._cached_module = self._jit_module
            else:
                if self._backend == "auto":
                    if {
                        torch.float8_e4m3fn,
                        torch.float8_e5m2,
                    } & {q_data_type, kv_data_type}:
                        self._backend = determine_attention_backend(
                            self.device,
                            PosEncodingMode[pos_encoding_mode].value,
                            False,  # use_fp16_qk_reductions
                            False,  # use_custom_mask
                            q_data_type,
                            kv_data_type,
                            head_dim_qk=head_dim,
                            head_dim_vo=head_dim,
                        )
                    else:
                        self._backend = "fa2"
                if q_len_per_req > 1 and self._backend == "fa3":
                    raise NotImplementedError(
                        "q_len_per_req > 1 is currently only supported on the "
                        "fa2 tensor-core backend."
                    )
                if (
                    self._backend == "fa2"
                    and q_data_type == torch.float8_e4m3fn
                    and not (
                        get_compute_capability(self.device) == (12, 0)
                        and kv_data_type == torch.float8_e4m3fn
                        and o_data_type == torch.bfloat16
                        and head_dim == 256
                        and pos_encoding_mode == "NONE"
                        and logits_soft_cap == 0
                        and q_len_per_req == 1
                        and num_qo_heads // num_kv_heads in (1, 2, 4, 8)
                    )
                ):
                    raise NotImplementedError(
                        "The fa2 tensor-core decode takes an e4m3 query only on SM120, "
                        "for single-token requests with an e4m3 KV cache, bfloat16 "
                        "output, head_dim 256, no RoPE or soft cap, and 1, 2, 4 or 8 "
                        "query heads per KV head."
                    )
                self._cached_module = get_batch_prefill_module(
                    self._backend,
                    q_data_type,
                    kv_data_type,
                    o_data_type,
                    indptr.dtype,
                    head_dim,  # head_dim_qk
                    head_dim,  # head_dim_vo
                    PosEncodingMode[pos_encoding_mode].value,
                    window_left != -1,  # use_sliding_window
                    logits_soft_cap > 0,  # use_logits_soft_cap
                    False,  # use_fp16_qk_reduction
                    use_token_head_sf,
                )

            args = [
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                self._pin_memory_int_workspace_buffer,
                qo_indptr_host,
                indptr_host,
                kv_lens_arr_host,
                batch_size * q_len_per_req,  # total_num_rows
                batch_size,
                num_qo_heads,
                num_kv_heads,
                page_size,
                self.is_cuda_graph_enabled,
                head_dim,
                head_dim,
                is_causal,  # causal
                window_left,
            ]
            if self._backend == "fa2":
                args.append(fixed_split_size)
                args.append(disable_split_kv)
                args.append(0)  # num_colocated_ctas
                args.append(q_len_per_req)  # uniform_q_len
                args.append(True)  # fixed_uniform_q_len
                # An XQA route keeps this plan only for calls XQA cannot serve, and takes uniform batches, so the
                # headroom would only add workspace there.
                args.append(
                    0
                    if self._use_xqa_mtp_decode
                    else _split_kv_headroom_for_fa2_plan(
                        split_kv_headroom, kv_data_type, self.device
                    )
                )  # split_kv_headroom
            self._plan_info = self._cached_module.plan(
                *args,
            )
        else:
            if self._jit_module is not None:
                self._cached_module = self._jit_module
            else:
                self._cached_module = get_batch_decode_module(
                    q_data_type,
                    kv_data_type,
                    o_data_type,
                    indptr.dtype,
                    head_dim,  # head_dim_qk
                    head_dim,  # head_dim_vo
                    PosEncodingMode[pos_encoding_mode].value,
                    window_left != -1,  # use_sliding_window
                    logits_soft_cap > 0,  # use_logits_soft_cap
                )
            self._plan_info = self._cached_module.plan(
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                self._pin_memory_int_workspace_buffer,
                indptr_host,
                batch_size,
                num_qo_heads,
                num_kv_heads,
                page_size,
                self.is_cuda_graph_enabled,
                window_left,
                logits_soft_cap,
                head_dim,
                head_dim,
                torch.empty(0, dtype=q_data_type),
                torch.empty(0, dtype=kv_data_type),
            )

        self._pos_encoding_mode = pos_encoding_mode
        self._window_left = window_left
        self._window_right = window_right
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        self._q_len_per_req = q_len_per_req
        self._is_causal = is_causal
        self._split_kv_headroom = frozen_split_kv_headroom
        self._freeze_auto_route()

    def _freeze_auto_route(self) -> None:
        if self.is_cuda_graph_enabled and self._cudnn_auto_frozen is None:
            self._cudnn_auto_frozen = self._cudnn_auto

    def _check_cudnn_plan(
        self,
        batch_size: int,
        page_size: int,
        kv_lens_arr_host: torch.Tensor,
        block_tables: Optional[torch.Tensor],
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        o_data_type: torch.dtype,
        pos_encoding_mode: str,
        logits_soft_cap: float,
    ) -> None:
        """Reject a cuDNN plan before it changes any of the live plan's state."""
        if logits_soft_cap > 0:
            raise NotImplementedError(
                "cudnn decode backend does not support logits_soft_cap."
            )
        if pos_encoding_mode != "NONE":
            raise NotImplementedError(
                "cudnn decode backend does not apply position encoding "
                f"(pos_encoding_mode must be 'NONE'); got {pos_encoding_mode!r}."
            )
        half = (torch.float16, torch.bfloat16)
        fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
        if q_data_type in fp8:
            # Full FP8: the caller quantizes q; run() binds q/k/v descales.
            if kv_data_type != q_data_type or o_data_type not in half:
                raise NotImplementedError(
                    "cudnn decode backend with an FP8 query requires kv_data_type "
                    "equal to q_data_type and o_data_type torch.float16 or "
                    f"torch.bfloat16; got q={q_data_type}, kv={kv_data_type}, "
                    f"o={o_data_type}."
                )
        elif q_data_type not in half or not (
            q_data_type == kv_data_type == o_data_type
        ):
            hint = (
                " For an FP8 KV cache, quantize q to the cache dtype "
                "(q_data_type=kv_data_type) and pass its descale as run(q_scale=...)."
                if kv_data_type in fp8
                else ""
            )
            raise NotImplementedError(
                "cudnn decode backend requires q, kv and o to share one fp16 or bf16 "
                f"dtype; got q={q_data_type}, kv={kv_data_type}, o={o_data_type}."
                + hint
            )

        longest = int(kv_lens_arr_host.max())
        if block_tables is not None:
            if block_tables.device != self.device:
                raise ValueError(
                    "cudnn decode backend requires block_tables on the wrapper "
                    f"device ({self.device}), got {block_tables.device}"
                )
            required_pages = -(-longest // page_size)
            if (
                block_tables.shape[0] != batch_size
                or block_tables.shape[1] < required_pages
            ):
                raise ValueError(
                    "cudnn decode backend: block_tables "
                    f"{tuple(block_tables.shape)} cannot hold every planned "
                    f"sequence (need {(batch_size, required_pages)} for "
                    f"max kv_len={longest}, page_size={page_size})."
                )
            return
        _, max_pages = _cudnn_auto_table_extent(longest, page_size)
        table = self._cudnn_block_tables
        if (
            self.is_cuda_graph_enabled
            and table is not None
            and (table.shape[0] != batch_size or table.shape[1] < max_pages)
        ):
            raise ValueError(
                "cudnn decode backend: the auto-built block table "
                f"{tuple(table.shape)} is captured by the CUDA graph and cannot "
                f"grow to {(batch_size, max_pages)}; pass a fixed block_tables to "
                "plan() sized for the longest sequence the graph will see."
            )

    def _plan_cudnn(
        self,
        indptr_host: torch.Tensor,
        indices: torch.Tensor,
        batch_size: int,
        page_size: int,
        kv_lens_arr_host: torch.Tensor,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        o_data_type: torch.dtype,
        pos_encoding_mode: str,
        window_left: int,
        logits_soft_cap: float,
        q_len_per_req: int,
        non_blocking: bool,
    ) -> None:
        """Plan for backend='cudnn': validate, stage KV lengths and a dense block table."""
        if not self._user_block_tables:
            max_kv_len, max_pages = _cudnn_auto_table_extent(
                int(kv_lens_arr_host.max()), page_size
            )
            table = self._cudnn_block_tables
            reuse = (
                table is not None
                and table.shape[0] == batch_size
                and table.shape[1] >= max_pages
            )
            if reuse:
                max_pages = table.shape[1]
                max_kv_len = max_pages * page_size
            # Fill on the host first: a malformed row fails before the live plan changes.
            indices_host = indices.to("cpu")
            host_table = torch.zeros((batch_size, max_pages), dtype=torch.int32)
            for i in range(batch_size):
                begin = int(indptr_host[i])
                end = int(indptr_host[i + 1])
                host_table[i, : end - begin] = indices_host[begin:end]

        self._page_size = page_size
        if self._cudnn_q_lens_shape != (batch_size, q_len_per_req):
            # CUDA-graph mode freezes both dimensions before reaching here.
            # Keep this allocation on the wrapper even if a prepared graph is
            # replaced (e.g. a later run requests LSE).
            self._cudnn_q_lens_view = torch.full(
                (batch_size, 1, 1, 1),
                q_len_per_req,
                dtype=torch.int32,
                device=self.device,
            )
            self._cudnn_q_lens_shape = (batch_size, q_len_per_req)
        if self._kv_lens_buffer is None or batch_size > self._kv_lens_buffer.shape[0]:
            self._kv_lens_buffer = torch.empty(
                (batch_size,), dtype=torch.int32, device=self.device
            )
            self._cudnn_kv_lens_view = None
        # Reuse the descriptor view while updating its backing storage. A
        # compatible replan does not need another slice/view allocation.
        if (
            self._cudnn_kv_lens_view is None
            or self._cudnn_kv_lens_view.shape[0] != batch_size
        ):
            self._cudnn_kv_lens_view = self._kv_lens_buffer[:batch_size].view(
                batch_size, 1, 1, 1
            )
        kv_lens_buffer = self._kv_lens_buffer
        if kv_lens_buffer.shape[0] != batch_size:
            kv_lens_buffer = kv_lens_buffer[:batch_size]
        kv_lens_buffer.copy_(
            kv_lens_arr_host.to(torch.int32), non_blocking=non_blocking
        )

        if self._user_block_tables:
            # Caller-owned table: its width bounds the walk, so key the graph on it.
            self._max_kv_len = self._block_tables.shape[1] * page_size
            return

        if not reuse:
            table = torch.empty(
                (batch_size, max_pages), dtype=torch.int32, device=self.device
            )
            self._cudnn_block_tables = table
        table.copy_(host_table, non_blocking=non_blocking)
        self._block_tables = table
        self._max_kv_len = max_kv_len

    @flashinfer_api
    def prewarm_paged_kv_stride_variant(self, variant: str = "independent") -> None:
        r"""Load a lazy tensor-core paged-KV-stride variant after :meth:`plan`.

        Call this method before CUDA graph capture when a planned standard FA2
        tensor-core decode wrapper will receive K and V tensors with different
        data strides.

        Parameters
        ----------
        variant : str
            The paged-KV-stride variant to prewarm. The only supported value is
            ``"independent"`` (the default), for K and V with different data strides.
        """
        if (
            getattr(self, "_plan_info", None) is None
            or getattr(self, "_cached_module", None) is None
        ):
            raise RuntimeError(
                "plan() must complete before prewarming a paged-KV-stride variant."
            )
        if not self.use_tensor_cores:
            raise RuntimeError("Paged-KV-stride prewarm requires tensor-core decode.")
        if self._jit_module is not None:
            raise RuntimeError(
                "Paged-KV-stride prewarm is not supported for a custom JIT module."
            )
        if self._backend != "fa2":
            raise RuntimeError(
                "Paged-KV-stride prewarm requires a standard FA2 plan, "
                f"got backend={self._backend!r}."
            )
        with torch.cuda.device(self.device):
            self._cached_module.prewarm_paged_kv_stride_variant(variant)

    begin_forward = plan

    def forward(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        pos_encoding_mode: str = "NONE",
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ) -> torch.Tensor:
        r"""Warning: this function is deprecated, please use :meth:`run` instead."""
        if self._batch_invariant is not None:
            self._batch_invariant.validate_forward_options(
                sm_scale=sm_scale,
                pos_encoding_mode=pos_encoding_mode,
                logits_soft_cap=logits_soft_cap,
                rope_scale=rope_scale,
                rope_theta=rope_theta,
                window_left=window_left,
            )
            return self.run(
                q, paged_kv_cache, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
            )
        self._pos_encoding_mode = pos_encoding_mode
        self._window_left = window_left
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        return self.run(
            q, paged_kv_cache, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
        )

    @overload
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args,
        q_scale: Optional[float] = None,
        k_scale: Optional[Union[float, torch.Tensor]] = None,
        v_scale: Optional[Union[float, torch.Tensor]] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[False] = False,
        enable_pdl: Optional[bool] = None,
        window_left: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        q_len_per_req: Optional[int] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> torch.Tensor: ...

    @overload
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args,
        q_scale: Optional[float] = None,
        k_scale: Optional[Union[float, torch.Tensor]] = None,
        v_scale: Optional[Union[float, torch.Tensor]] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[True] = True,
        enable_pdl: Optional[bool] = None,
        window_left: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        q_len_per_req: Optional[int] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    @flashinfer_api(trace=gqa_paged_decode_trace)
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args,
        q_scale: Optional[float] = None,
        k_scale: Optional[Union[float, torch.Tensor]] = None,
        v_scale: Optional[Union[float, torch.Tensor]] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        enable_pdl: Optional[bool] = None,
        window_left: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        q_len_per_req: Optional[int] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        kv_cache_sf: Optional[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Compute batch decode attention between query and paged kv cache.

        Parameters
        ----------
        q : torch.Tensor
            The query tensor, shape: ``[batch_size * q_len_per_req, num_qo_heads, head_dim]``
            On the trtllm-gen and cute-dsl backends the q_len_per_req implied
            by ``q.shape[0]`` may differ from the planned value; the fa2/fa3
            tensor-core path requires it to match :meth:`plan`.
            XQA MTP is selected only for the documented SM90 graph-mode
            ``auto`` shapes; other plans retain the existing route.
        paged_kv_cache : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            The paged KV-Cache stored as a tuple of tensors or a single tensor:

            * a tuple ``(k_cache, v_cache)`` of 4-D tensors, each with shape:
              ``[max_num_pages, page_size, num_kv_heads, head_dim]`` if :attr:`kv_layout` is ``NHD``,
              and ``[max_num_pages, num_kv_heads, page_size, head_dim]`` if :attr:`kv_layout` is ``HND``.

            * a single 5-D tensor with shape:
              ``[max_num_pages, 2, page_size, num_kv_heads, head_dim]`` if
              :attr:`kv_layout` is ``NHD``, and
              ``[max_num_pages, 2, num_kv_heads, page_size, head_dim]`` if
              :attr:`kv_layout` is ``HND``. Where ``paged_kv_cache[:, 0]`` is the key-cache and
              ``paged_kv_cache[:, 1]`` is the value-cache.

            For NVFP4 ``torch.uint8`` caches, the last dimension is
            ``head_dim // 2`` because each byte stores two FP4 values.
        *args
            Additional arguments for the custom kernel.
        q_scale : Optional[float]
            The calibration scale of query for fp8 input, if not provided, will be set to ``1.0``.
        k_scale : Optional[Union[float, torch.Tensor]]
            The calibration scale of key for fp8 or nvfp4 input, if not provided, will be set to ``1.0``.
        v_scale : Optional[Union[float, torch.Tensor]]
            The calibration scale of value for fp8 or nvfp4 input, if not provided, will be set to ``1.0``.
        out : Optional[torch.Tensor]
            The output tensor, if not provided, will be allocated internally. Must be zero-init for cute-dsl backend.
        lse : Optional[torch.Tensor]
            The log-sum-exp of attention logits, if not provided, will be allocated internally.
        return_lse : bool
            Whether to return the logsumexp of attention scores, defaults to ``False``.
        enable_pdl : bool
            Whether to enable Programmatic Dependent Launch (PDL). See https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
            Only supported for >= sm90, and currently only for FA2 and CUDA core decode.
        window_left : Optional[int]
            Per-call sliding-window bound. Must either be ``None`` (default,
            inherit the value from :meth:`plan`) or equal the value passed to
            :meth:`plan` (the kernel asserts this). Passing ``-1`` to
            :meth:`plan` disables the sliding window for the entire batch.
        sinks : Optional[torch.Tensor]
            Per-head attention sink logits, shape ``[num_qo_heads]``. When
            provided, ``sinks[head_idx]`` is appended to each row of the
            softmax denominator (Streaming-LLM / Attention-Sinks). The dtype
            requirement is backend-specific and validated by the underlying
            kernel; pass ``None`` to disable.
        q_len_per_req : Optional[int]
            DEPRECATED — pass to :meth:`plan` instead. When provided here, emits
            a :class:`DeprecationWarning` and is used to validate the run-time value
            inferred from q.size(0). Scheduled for removal in a future release.
        skip_softmax_threshold_scale_factor: Optional[float] = None
            threshold scale factor for skipping softmax operations.
            Providing a value for this parameter enables skip-softmax sparsity as described in: https://arxiv.org/abs/2512.12087
            If no value is provided, then standard attention is used.
            Setting the threshold to a higher value generally increases kernel performance at the cost of accuracy degradation.
            The actual threshold value equals the provided threshold_scale_factor divided by the context length.
        kv_cache_sf : Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]
            Per-block scale factors for NVFP4 KV cache. Accepts the same formats as
            ``paged_kv_cache``:

            * a tuple ``(k_scales, v_scales)`` of 4-D tensors, each with shape:
              ``[num_pages, page_size, num_kv_heads, head_dim // 16]`` if :attr:`kv_layout` is ``NHD``,
              and ``[num_pages, num_kv_heads, page_size, head_dim // 16]`` if :attr:`kv_layout` is ``HND``.
            * a single 5-D tensor with shape:
              ``[num_pages, 2, page_size, num_kv_heads, head_dim // 16]`` if :attr:`kv_layout` is ``NHD``,
              and ``[num_pages, 2, num_kv_heads, page_size, head_dim // 16]`` if :attr:`kv_layout` is ``HND``,
              where dim 1 holds k (index 0) and v (index 1) scales.

            Both tensors have dtype ``torch.float8_e4m3fn``.

            Currently, NVFP4 KV supports the ``fa2`` and ``trtllm-gen`` backends;
            ``fa2`` requires ``use_tensor_cores=True``.

            With ``use_token_head_sf=True`` (plan time), ``kv_cache_sf`` must be a
            ``(k_sf, v_sf)`` tuple of ``float32`` tensors mirroring the KV layout
            minus ``head_dim``: ``[num_pages, page_size, num_kv_heads]`` if
            :attr:`kv_layout` is ``NHD``, and ``[num_pages, num_kv_heads, page_size]``
            if ``HND``. The tensors may be non-contiguous views (e.g. sliced out of
            an inline slot layout).
        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            If :attr:`return_lse` is ``False``, the attention output, shape:
            ``[batch_size * q_len_per_req, num_qo_heads, head_dim]``.
            If :attr:`return_lse` is ``True``, a tuple of two tensors:

            * attention output, shape:
              ``[batch_size * q_len_per_req, num_qo_heads, head_dim]``
            * logsumexp of attention scores, shape:
              ``[batch_size * q_len_per_req, num_qo_heads]``.
        """
        if enable_pdl is None:
            enable_pdl = device_support_pdl(q.device)
        k_cache, v_cache = _unpack_paged_kv_cache(paged_kv_cache, self._kv_layout)
        if self._batch_invariant is not None:
            self._batch_invariant.refuse(positional_arguments=args or None)
            if q_len_per_req is not None:
                warnings.warn(
                    "Passing `q_len_per_req` to BatchDecodeWithPagedKVCacheWrapper.run() "
                    "is deprecated; pass it to plan() instead. Scheduled for removal "
                    "in a future release.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            if q_len_per_req is not None and q_len_per_req != self._q_len_per_req:
                raise ValueError(
                    f"q_len_per_req={q_len_per_req} at run() but plan() used "
                    f"{self._q_len_per_req}; re-plan with the matching q_len_per_req."
                )
            return self._batch_invariant.run(
                q,
                k_cache,
                v_cache,
                out=out,
                return_lse=return_lse,
                lse=lse,
                window_left=window_left,
                scales=(q_scale, k_scale, v_scale),
                sinks=sinks,
                kv_cache_sf=kv_cache_sf,
                skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
                enable_pdl=enable_pdl,
            )

        if getattr(self, "_use_token_head_sf", False):
            # FP8 token-head scale uses the standard KV layout (last dim == head_dim);
            # the scale is a separate float32 tensor passed via kv_cache_sf.
            # Decode requires head_dim_qk == head_dim_vo, so both share q's head dim.
            expected_head_dim = q.shape[-1]
            if k_cache.shape[-1] != expected_head_dim:
                raise ValueError(
                    f"use_token_head_sf requires K cache last dim = head_dim "
                    f"({expected_head_dim}), got {k_cache.shape[-1]}"
                )
            if v_cache.shape[-1] != expected_head_dim:
                raise ValueError(
                    f"use_token_head_sf requires V cache last dim = head_dim "
                    f"({expected_head_dim}), got {v_cache.shape[-1]}"
                )

        if k_cache.dtype == torch.uint8 or v_cache.dtype == torch.uint8:
            if kv_cache_sf is None:
                raise ValueError("kv_cache_sf must be provided for NVFP4 KV cache.")
        if getattr(self, "_use_token_head_sf", False):
            # FP8 per-(token, head) scale: kv_cache_sf is a (k_sf, v_sf) tuple of
            # float32 tensors mirroring the KV layout minus head_dim (3-D paged).
            # Pass through as-is — the 4-D/5-D expansion in _unpack_paged_kv_cache
            # is NVFP4-specific and would misinterpret the page_size dim.
            if not isinstance(kv_cache_sf, (tuple, list)) or len(kv_cache_sf) != 2:
                raise ValueError(
                    "use_token_head_sf requires kv_cache_sf to be a "
                    "(k_sf, v_sf) tuple of float32 tensors"
                )
            key_block_scales, value_block_scales = kv_cache_sf
        else:
            key_block_scales, value_block_scales = (
                _unpack_paged_kv_cache(kv_cache_sf, self._kv_layout)
                if kv_cache_sf is not None
                else (None, None)
            )

        if self._kv_layout == "NHD":
            page_size = k_cache.shape[1]
        else:
            page_size = k_cache.shape[2]
        if getattr(self, "_use_token_head_sf", False):
            # Scale tensors mirror the KV layout minus head_dim; they may be
            # non-contiguous views (e.g. sliced out of an inline slot), so only
            # the logical shape and dtype are checked.
            num_pages = k_cache.shape[0]
            if self._kv_layout == "NHD":
                expected_sf_shape = (num_pages, page_size, self._num_kv_heads)
            else:
                expected_sf_shape = (num_pages, self._num_kv_heads, page_size)
            for name, sf in (("k_sf", key_block_scales), ("v_sf", value_block_scales)):
                if sf is None:
                    raise ValueError(
                        "use_token_head_sf requires both k_sf and v_sf in kv_cache_sf"
                    )
                if sf.dtype != torch.float32:
                    raise ValueError(f"{name} must be float32, got {sf.dtype}")
                if tuple(sf.shape) != expected_sf_shape:
                    raise ValueError(
                        f"{name} must have shape {expected_sf_shape} for "
                        f"kv_layout={self._kv_layout!r}, got {tuple(sf.shape)}"
                    )
        _check_cached_qkv_data_type(
            q, k_cache, self._cached_q_data_type, self._cached_kv_data_type
        )
        actual_batch_size = self._paged_kv_last_page_len_buf.size(0)
        # Soft-deprecation: q_len_per_req moved to plan(). Accept it at run()
        # with a warning and use to validate q.size(0)
        if q_len_per_req is not None:
            warnings.warn(
                "Passing `q_len_per_req` to BatchDecodeWithPagedKVCacheWrapper.run() "
                "is deprecated; pass it to plan() instead. Scheduled for removal "
                "in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            expected_q_len = actual_batch_size * q_len_per_req
            if q.size(0) != expected_q_len:
                raise ValueError(
                    f"q.shape[0] ({q.size(0)}) does not match batch_size * q_len_per_req "
                    f"({actual_batch_size} * {q_len_per_req} = {expected_q_len}). "
                    f"For batch decode, q must have shape [batch_size * q_len_per_req, num_heads, head_dim]."
                )
        else:
            # Infer runtime q_len from q.size(0). Doesn't need to match planned q_len
            q_len_per_req = q.size(0) // actual_batch_size

        if not self.use_tensor_cores and not self._uses_cudnn and q_len_per_req > 1:
            raise ValueError(
                f"q implies q_len_per_req={q_len_per_req}, but the "
                "non-tensor-core decode kernel only supports q_len_per_req=1."
            )
        planned_q_len = getattr(self, "_q_len_per_req", 1) or 1
        if (
            (self.use_tensor_cores or self._uses_cudnn)
            and self._backend not in ("trtllm-gen", "cute-dsl")
            and q_len_per_req != planned_q_len
        ):
            # The fa2/fa3 tensor-core path bakes q_len into the planned
            # qo_indptr and mask mode, so a mismatched q cannot be remapped
            # at run time.
            raise ValueError(
                f"q implies q_len_per_req={q_len_per_req} but plan() used "
                f"{planned_q_len}; re-plan with the matching q_len_per_req."
            )

        # Convert NHD layout to HND for trtllm-gen backend
        if self._backend == "trtllm-gen" and self._kv_layout == "NHD":
            k_cache = k_cache.transpose(-3, -2)
            v_cache = v_cache.transpose(-3, -2)
            if key_block_scales is not None:
                print(
                    "[WARNING] NVFP4 KV cache with NHD layout will be converted to HND, "
                    "incurring extra transpose and contiguous copy overhead. "
                    "Use kv_layout='HND' for better performance."
                )
                k_cache = k_cache.contiguous()
                v_cache = v_cache.contiguous()
                key_block_scales = key_block_scales.transpose(-3, -2).contiguous()
                value_block_scales = value_block_scales.transpose(-3, -2).contiguous()

        pos_encoding_mode = self._pos_encoding_mode
        window_left = self._window_left if window_left is None else window_left
        if self._backend not in ("trtllm-gen",):
            # NOTE(Siyuan): since window_left is appeared in the plan function, we need to make sure it is the same as the one in the plan function.
            # Remove this check if the backend supports dynamic window_left.
            assert window_left == self._window_left
        logits_soft_cap = self._logits_soft_cap
        sm_scale = self._sm_scale
        rope_scale = self._rope_scale
        rope_theta = self._rope_theta
        _check_pos_encoding_mode(pos_encoding_mode)
        if logits_soft_cap is None:
            logits_soft_cap = 0.0
        if sm_scale is None:
            head_dim = q.shape[-1]
            sm_scale = 1.0 / math.sqrt(head_dim)
        # cuDNN FP8 binds q/k descales as graph operands; folding them here would
        # launch two discarded tensor ops per step when they are device tensors.
        cudnn_fp8 = self._backend == "cudnn" and is_float8(q)
        if q_scale is not None and not cudnn_fp8:
            sm_scale *= q_scale
        if k_scale is not None and not cudnn_fp8:
            sm_scale *= k_scale
        if rope_scale is None:
            rope_scale = 1.0
        if rope_theta is None:
            rope_theta = 1e4

        if return_lse:
            if lse is None:
                lse = torch.empty(
                    (q.size(0), q.size(1)), dtype=torch.float32, device=q.device
                )
            else:
                check_shape_dtype_device(
                    lse, (q.size(0), q.size(1)), torch.float32, q.device, "lse"
                )

        if self._backend == "cutile":
            if return_lse:
                raise NotImplementedError(
                    "cuTile decode backend does not support return_lse."
                )
            if sinks is not None:
                raise NotImplementedError(
                    "cuTile decode backend does not support attention sinks."
                )
            if kv_cache_sf is not None:
                raise NotImplementedError(
                    "cuTile decode backend does not support NVFP4 KV cache."
                )
            if self._kv_layout != "NHD":
                raise NotImplementedError(
                    "cuTile decode backend requires kv_layout='NHD'."
                )
            if q.shape[0] != actual_batch_size:
                raise NotImplementedError(
                    "cuTile decode backend requires q_len_per_req == 1 "
                    f"(got q.shape[0]={q.shape[0]}, batch_size={actual_batch_size})."
                )
            from .attention.kernels.cutile.fmha_decode_bsr_cutile import (
                fmha_decode_bsr_cutile,
            )

            # This branch returns before the shared out / out_dtype handling
            # below, so honor the planned o_data_type here as well: allocate with
            # it when the caller passed no out, and otherwise validate the buffer
            # we were handed rather than letting the kernel write a tensor whose
            # dtype disagrees with plan().
            cutile_out_dtype = getattr(self, "_cached_o_data_type", None) or q.dtype
            cutile_out_shape = q.shape[:-1] + (v_cache.shape[-1],)
            if out is None:
                out = torch.empty(
                    cutile_out_shape, dtype=cutile_out_dtype, device=q.device
                )
            else:
                check_shape_dtype_device(
                    out, cutile_out_shape, cutile_out_dtype, q.device, "out"
                )

            # Both the block table and the device KV-lengths are materialized at
            # plan() time (see the cuTile plan branch), so run() does only
            # device->device ops (no host .item() sync, no CPU->CUDA copy) and is
            # safe to capture in a CUDA graph.
            actual_seq_lens = self._kv_lens_device.to(device=q.device)
            block_tables = self._block_tables.to(device=q.device, dtype=torch.int32)

            return fmha_decode_bsr_cutile(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                actual_seq_lens=actual_seq_lens,
                block_tables=block_tables,
                k_scale=sm_scale,
                v_scale=1.0 if v_scale is None else v_scale,
                outputs=out,
            )

        if self._backend == "cute-dsl" and out is None:
            out = None  # Let cute-dsl wrapper handle the alloc
        elif out is None:
            out_dtype = getattr(self, "_cached_o_data_type", None) or q.dtype
            # For NVFP4 KV (uint8 packed), v_cache last dim is head_dim//2;
            # use q's head_dim for output instead
            # NVFP4 packed: unpacked VO width is packed bytes * 2 (supports
            # asymmetric QK/VO plans; q.shape[-1] assumed QK == VO).
            # Only the NVFP4 packed path (uint8 KV) stores VO at half width;
            # derive the doubled output width from the KV dtype, not merely from
            # kv_cache_sf being present, so a stray scale-factor tensor on a
            # non-uint8 cache can't silently miscompute the output shape.
            out_head_dim = (
                v_cache.shape[-1] * 2
                if kv_cache_sf is not None and v_cache.dtype == torch.uint8
                else v_cache.shape[-1]
            )
            out = torch.empty(
                q.shape[:-1] + (out_head_dim,), dtype=out_dtype, device=q.device
            )
        else:
            out_dtype = getattr(self, "_cached_o_data_type", None) or q.dtype
            check_shape_dtype_device(out, q.shape, out_dtype, q.device, "out")

        if self._backend == "cute-dsl":
            if kv_cache_sf is not None:
                raise NotImplementedError(
                    "cute-dsl decode backend does not support NVFP4 KV cache"
                )
            # Kernel expects logical NHD; HND data is presented via transpose.
            if self._kv_layout == "HND":
                k_cache_view = k_cache.transpose(-3, -2)
                v_cache_view = v_cache.transpose(-3, -2)
            else:
                k_cache_view = k_cache
                v_cache_view = v_cache
            # Fold v_scale into the kernel's o_scale — the cute-dsl kernel
            # applies it in the reduction epilogue for free, replacing the
            # post-kernel `out *= v_scale` that other backends still need.
            o_scale = None if v_scale is None else float(v_scale)
            out = self._cute_dsl_wrapper.run(
                q,
                k_cache_view,
                v_cache_view,
                out=out,
                sm_scale=sm_scale,
                o_scale=o_scale,
                sinks=sinks,
                skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
                lse=lse if return_lse else None,
                enable_pdl=enable_pdl,
            )
            return (out, lse) if return_lse else out

        use_xqa_mtp_decode_run = (
            self._use_xqa_mtp_decode
            and q_len_per_req > 1
            and not return_lse
            and lse is None
            and key_block_scales is None
            and value_block_scales is None
            and skip_softmax_threshold_scale_factor is None
        )
        if use_xqa_mtp_decode_run:
            if self._block_tables is None or self._kv_lens_buffer is None:
                raise RuntimeError("XQA MTP decode metadata is not initialized")
            if self._max_kv_len is None:
                raise RuntimeError("XQA MTP decode max KV length is not initialized")
            if (
                self._xqa_mtp_causal_mask is None
                or self._xqa_mtp_q_len_per_req != q_len_per_req
                or self._xqa_mtp_causal_mask.shape[0] != actual_batch_size
            ):
                self._xqa_mtp_causal_mask = _make_xqa_mtp_causal_mask(
                    actual_batch_size, q_len_per_req, q.device
                )
                self._xqa_mtp_q_len_per_req = q_len_per_req

            xqa_batch_decode_with_kv_cache(
                query=q,
                kv_cache=(k_cache, v_cache),
                workspace_buffer=self._float_workspace_buffer,
                block_tables=self._block_tables,
                seq_lens=self._kv_lens_buffer[:actual_batch_size],
                max_seq_len=self._max_kv_len,
                bmm1_scale=sm_scale,
                bmm2_scale=1.0,
                window_left=window_left,
                out=out,
                sinks=sinks,
                kv_layout=self._kv_layout,
                enable_pdl=enable_pdl,
                q_len_per_req=q_len_per_req,
                o_scale=1.0,
                mask=self._xqa_mtp_causal_mask,
            )
            is_float_one = isinstance(v_scale, float) and v_scale == 1.0
            if v_scale is not None and not is_float_one:
                if is_float8(out):
                    out = (out.to(torch.float32) * v_scale).to(out.dtype)
                else:
                    out *= v_scale
            return out
        elif self._backend == "trtllm-gen":
            q = q.view(q.size(0) // q_len_per_req, q_len_per_req, q.size(1), q.size(2))

        trtllm_gen_bmm2_scale: Optional[Union[float, torch.Tensor]] = None

        if self._uses_cudnn:
            if kv_cache_sf is not None:
                raise NotImplementedError(
                    "cudnn decode backend does not support NVFP4 KV cache."
                )
            if skip_softmax_threshold_scale_factor is not None:
                raise NotImplementedError(
                    "cudnn decode backend does not support skip-softmax."
                )
            if v_cache.dtype != self._cached_kv_data_type:
                raise ValueError(
                    f"The dtype of v {v_cache.dtype} does not match the kv_data_type "
                    f"{self._cached_kv_data_type} specified in plan function."
                )
            # The cuDNN graph is built from strides, so an NHD cache is presented
            # as a transposed [pages, heads, page_size, head_dim] view (no copy).
            if self._kv_layout == "NHD":
                k_cache = k_cache.transpose(-3, -2)
                v_cache = v_cache.transpose(-3, -2)
            if q.stride(-1) != 1:
                q = q.contiguous()
            fp8_scales: dict[str, Any] = {}
            if cudnn_fp8:
                # The graph takes q/k/v descales as runtime operands (v scales
                # O in-kernel); sm_scale was left unfolded above.
                fp8_scales = dict(q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)
                v_scale = None
            # Staged at plan() time (device buffers, no host sync): safe to capture.
            # The graph is prepared once per signature (validation, graph-cache
            # lookup, variant pack); a step rebinds q / caches / out / lse and runs.
            # q has batch * q_len_per_req consecutive rows per request; the graph
            # applies the bottom-right causal diagonal for q_len > 1, the left
            # window bound and the per-head sink logits.
            kv_lens = self._cudnn_kv_lens_view
            if kv_lens is None or kv_lens.shape[0] != actual_batch_size:
                kv_lens = self._kv_lens_buffer[:actual_batch_size].view(
                    actual_batch_size, 1, 1, 1
                )
            signature = dict(
                max_sequence_kv=self._max_kv_len,
                actual_seq_lens_kv=kv_lens,
                block_tables=self._block_tables,
                return_lse=return_lse,
                q_len_per_req=q_len_per_req,
                window_left=window_left,
            )
            if not _CUDNN_GRAPH_AVAILABLE:
                # No cuDNN graph API installed: the public entry point's cubin fallback.
                cudnn_batch_decode_with_kv_cache(
                    q,
                    k_cache,
                    v_cache,
                    sm_scale,
                    self._float_workspace_buffer,
                    is_cuda_graph_compatible=self.is_cuda_graph_enabled,
                    out=out,
                    lse=lse,
                    sinks=sinks,
                    **signature,
                )
            else:
                prepared = self._cudnn_prepared
                if prepared is None or not prepared.matches(
                    q,
                    k_cache,
                    v_cache,
                    sm_scale,
                    out=out,
                    lse=lse,
                    sinks=sinks,
                    is_cuda_graph_compatible=self.is_cuda_graph_enabled,
                    **signature,
                ):
                    prepared = self._cudnn_prepared = prepare_cudnn_batch_decode(
                        q,
                        k_cache,
                        v_cache,
                        sm_scale,
                        out=out,
                        lse=lse,
                        sinks=sinks,
                        actual_seq_lens_q=self._cudnn_q_lens_view,
                        # Under use_cuda_graph the caller captures run(): the
                        # frontend's replay hint (1.31+) leads with the plan that
                        # is fastest on the GPU alone.
                        is_cuda_graph_compatible=self.is_cuda_graph_enabled,
                        **signature,
                    )
                prepared.run(
                    q,
                    k_cache,
                    v_cache,
                    out,
                    lse,
                    self._float_workspace_buffer,
                    actual_seq_lens_kv=kv_lens,
                    block_tables=self._block_tables,
                    sinks=sinks,
                    **fp8_scales,
                )
        elif self.use_tensor_cores:
            # trtllm-gen applies v_scale in-kernel as its bmm2 scale.
            if (
                self._backend == "trtllm-gen"
                and self._jit_module is None
                and v_scale is not None
            ):
                if isinstance(v_scale, (int, float)):
                    trtllm_gen_bmm2_scale = float(v_scale)
                elif (
                    isinstance(v_scale, torch.Tensor)
                    and v_scale.dtype == torch.float32
                    and v_scale.numel() == 1
                    and v_scale.device == q.device
                ):
                    trtllm_gen_bmm2_scale = v_scale
            run_args = [self._float_workspace_buffer]
            if self._backend == "trtllm-gen":
                assert self._trtllm_gen_multi_ctas_kv_counter_buffer is not None
                run_args.append(self._trtllm_gen_multi_ctas_kv_counter_buffer)
            run_args += [
                self._int_workspace_buffer,
                self._plan_info,
                q,
                k_cache,
                v_cache,
                self._qo_indptr_buf,
                self._paged_kv_indptr_buf,
                self._paged_kv_indices_buf,
                self._paged_kv_last_page_len_buf,
                out,
                lse,
                (
                    MaskMode.CAUSAL.value
                    if planned_q_len > 1
                    else MaskMode.NON_CAUSAL.value
                ),
                TensorLayout[self._kv_layout].value,
                window_left,
                enable_pdl,
            ]

            if self._jit_module is not None:
                run_args.extend(
                    prepare_jit_additional_args(
                        self._jit_additional_tensor_names,
                        {
                            "maybe_custom_mask": None,
                            "maybe_mask_indptr": None,
                            "maybe_alibi_slopes": lambda: _get_cache_alibi_slopes_buf(
                                q.shape[1], q.device
                            ),
                            "maybe_k_cache_sf": key_block_scales,
                            "maybe_v_cache_sf": value_block_scales,
                        },
                        args,
                    )
                )
            else:
                # Extract FP8 scale tensors from *args if q is FP8
                fp8_scale_q = None
                fp8_scale_k = None
                fp8_scale_v = None
                if is_float8(q) and len(args) >= 3:
                    fp8_scale_q = args[0]
                    fp8_scale_k = args[1]
                    fp8_scale_v = args[2]
                if self._backend == "trtllm-gen":
                    fp8_scale_v = trtllm_gen_bmm2_scale
                run_args += [
                    None,  # packed_custom_mask
                    None,  # mask_indptr_buf
                    _get_cache_alibi_slopes_buf(q.shape[1], q.device),
                    None,  # maybe_prefix_len_ptr
                    None,  # maybe_token_pos_in_items_ptr
                    None,  # maybe_max_item_len_ptr
                    logits_soft_cap,
                    sm_scale,
                    fp8_scale_q,
                    fp8_scale_k,
                    fp8_scale_v,
                    rope_scale,
                    rope_theta,
                    0,  # token_pos_in_items_len
                    self._workspace_size,
                ]

                if self._backend == "trtllm-gen":
                    bf16q_fp8kv_transform_mode = (
                        _TRTLLM_GEN_BF16Q_FP8KV_TRANSFORM_MODES["separate_kv"]
                        if q.dtype == torch.bfloat16
                        and k_cache.dtype == torch.float8_e4m3fn
                        and v_cache.dtype == torch.float8_e4m3fn
                        and out.dtype == torch.bfloat16
                        else 0
                    )
                    # decode.py's trtllm-gen paged_run (get_trtllm_gen_decode_module)
                    # has a different optional-param layout than prefill.py's paged_run
                    run_args += [
                        paged_kv_cache,
                        self._num_qo_heads,
                        self._num_kv_heads,
                        self._block_tables,
                        self._kv_lens_buffer,
                        page_size,
                        self._max_kv_len,
                        sinks,
                        key_block_scales,
                        value_block_scales,
                        skip_softmax_threshold_scale_factor,
                        True,  # uses_shared_paged_kv_idx
                        bf16q_fp8kv_transform_mode,
                    ]
                else:
                    run_args += [
                        self._num_qo_heads,
                        self._num_kv_heads,
                        self._block_tables,
                        self._kv_lens_buffer,
                        page_size,
                        None,  # max_q_len (not applicable for decode)
                        self._max_kv_len,
                        None,  # batch_size (not applicable for decode)
                        None,  # cum_seq_lens_q (not applicable for decode)
                        None,  # cum_seq_lens_kv (not applicable for decode)
                        sinks,
                        key_block_scales,
                        value_block_scales,
                        skip_softmax_threshold_scale_factor,
                        True,  # uses_shared_paged_kv_idx
                    ]

            self._cached_module.paged_run(*run_args)
            if self._use_xqa_mtp_decode:
                # FA2 fallback shares scratch with XQA; restore its semaphore
                # before a later XQA call or captured graph replay.
                self._float_workspace_buffer.view(torch.uint8)[
                    : 8 * 1024 * 1024
                ].zero_()
        else:
            # trtllm-gen does not need plan info
            if self._backend == "trtllm-gen" and self._plan_info is None:
                plan_info: List[int] = []
            else:
                plan_info = self._plan_info
            assert plan_info is not None, "plan info is not initialized"

            run_args = [
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                self._plan_info,
                q,
                k_cache,
                v_cache,
                self._paged_kv_indptr_buf,
                self._paged_kv_indices_buf,
                self._paged_kv_last_page_len_buf,
                out,
                lse,
                TensorLayout[self._kv_layout].value,
                window_left,
                enable_pdl,
            ]

            if self._jit_module is not None:
                run_args.extend(
                    prepare_jit_additional_args(
                        self._jit_additional_tensor_names,
                        {
                            "maybe_alibi_slopes": lambda: _get_cache_alibi_slopes_buf(
                                q.shape[1], q.device
                            ),
                        },
                        args,
                    )
                )
            else:
                run_args += [
                    _get_cache_alibi_slopes_buf(q.shape[1], q.device),
                    logits_soft_cap,
                    sm_scale,
                    rope_scale,
                    rope_theta,
                ]

            self._cached_module.run(*run_args)

        is_float_one = isinstance(v_scale, float) and v_scale == 1.0
        if v_scale is not None and not is_float_one and trtllm_gen_bmm2_scale is None:
            # TODO(Zihao): fused into kernel
            if is_float8(out):
                out = (out.to(torch.float32) * v_scale).to(out.dtype)
            else:
                out *= v_scale

        return (out, lse) if return_lse else out

    def forward_return_lse(
        self,
        q: torch.Tensor,
        paged_kv_cache: torch.Tensor,
        pos_encoding_mode: str = "NONE",
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Warning: this function is deprecated, please use :meth:`run_return_lse` instead."""
        if self._batch_invariant is not None:
            self._batch_invariant.validate_forward_options(
                sm_scale=sm_scale,
                pos_encoding_mode=pos_encoding_mode,
                logits_soft_cap=logits_soft_cap,
                rope_scale=rope_scale,
                rope_theta=rope_theta,
                window_left=window_left,
            )
            return self.run_return_lse(
                q, paged_kv_cache, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
            )
        self._pos_encoding_mode = pos_encoding_mode
        self._window_left = window_left
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        return self.run(
            q,
            paged_kv_cache,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            return_lse=True,
        )

    run_return_lse = functools.partialmethod(run, return_lse=True)


class CUDAGraphBatchDecodeWithPagedKVCacheWrapper(BatchDecodeWithPagedKVCacheWrapper):
    r"""CUDAGraph-compatible wrapper class for decode attention with a paged KV cache (first
    proposed in `vLLM <https://arxiv.org/abs/2309.06180>`_) for a batch of requests.

    Note that this wrapper may not be as efficient as :class:`BatchDecodeWithPagedKVCacheWrapper`
    because we won't dispatch to different kernels for different batch sizes/sequence lengths/etc
    to accommodate the CUDAGraph requirement.

    Check :ref:`our tutorial<kv-layout>` for page table layout.

    Note
    ----
    The :meth:`plan` method could not be captured by CUDAGraph.

    See Also
    --------
    :class:`BatchDecodeWithPagedKVCacheWrapper`
    """

    # No @flashinfer_api here: parent class BatchDecodeWithPagedKVCacheWrapper
    # already decorates __init__, so decorating again produces double log entries.
    def __init__(
        self,
        workspace_buffer: torch.Tensor,
        indptr_buffer: torch.Tensor,
        indices_buffer: torch.Tensor,
        last_page_len_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_tensor_cores: bool = False,
    ) -> None:
        r"""Constructor of :class:`BatchDecodeWithPagedKVCacheWrapper`.

        Parameters
        ----------
        workspace_buffer : torch.Tensor
            The user reserved workspace buffer on GPU used to store auxiliary data structures,
            recommended size is 128MB, the device of the workspace buffer should be the
            same as the device of the input tensors.

        indptr_buffer : torch.Tensor
            The user reserved buffer on GPU to store the indptr of the paged kv cache, should
            be large enough to store the indptr of maximum batch size (``[max_batch_size + 1]``)
            during the lifecycle of this wrapper.

        indices_buffer : torch.Tensor
            The user reserved buffer on GPU to store the page indices of the paged kv cache,
            should be large enough to store the maximum number of page indices
            (``max_num_pages``) during the lifecycle of this wrapper.

        last_page_len_buffer : torch.Tensor
            The user reserved buffer on GPU to store the number of entries in the last page,
            should be large enough to store the maximum batch size (``[max_batch_size]``)
            during the lifecycle of this wrapper.

        use_tensor_cores : bool
            Whether to use tensor cores for the computation. Will be faster for large group
            size in grouped query attention. Defaults to ``False``.

        kv_layout : str
            The layout of the input k/v tensors, could be either ``NHD`` or ``HND``.
        """
        super().__init__(
            workspace_buffer,
            kv_layout,
            use_cuda_graph=True,
            use_tensor_cores=use_tensor_cores,
            paged_kv_indptr_buffer=indptr_buffer,
            paged_kv_indices_buffer=indices_buffer,
            paged_kv_last_page_len_buffer=last_page_len_buffer,
        )


def _get_trtllm_gen_bmm1_scale_arg(
    bmm1_scale: Union[float, torch.Tensor],
    bmm1_scale_log2: Optional[torch.Tensor],
    device: torch.device,
) -> Union[float, torch.Tensor]:
    if bmm1_scale_log2 is not None:
        if not isinstance(bmm1_scale_log2, torch.Tensor):
            raise TypeError("bmm1_scale_log2 must be a torch.Tensor")
        if bmm1_scale_log2.dtype != torch.float32:
            raise TypeError("bmm1_scale_log2 tensor must have dtype torch.float32")
        if bmm1_scale_log2.device != device:
            raise ValueError("bmm1_scale_log2 must be on the same device as query")
        if bmm1_scale_log2.numel() != 1:
            raise ValueError(
                "bmm1_scale_log2 must be a single-element tensor "
                "(e.g. a narrow(0, i, 1) view of the precomputed scale workspace)"
            )
        return bmm1_scale_log2
    if isinstance(bmm1_scale, torch.Tensor):
        if bmm1_scale.dtype != torch.float32:
            raise TypeError("bmm1_scale tensor must have dtype torch.float32")
        return bmm1_scale * log2e
    return bmm1_scale


class TrtllmGenDecodeModule:
    def __init__(self) -> None:
        self._sm_count: Optional[int] = None
        self._mod = gen_trtllm_gen_fmha_module()
        self._op = self._mod.build_and_load()
        from flashinfer.jit.cubin_loader import setup_cubin_loader

        for library_path in self._mod.get_library_paths():
            setup_cubin_loader(library_path)

    def _paged_run(
        self,
        query: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        workspace_buffer: torch.Tensor,
        multi_ctas_kv_counter_buffer: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int,
        bmm1_scale: Union[float, torch.Tensor],
        bmm2_scale: Union[float, torch.Tensor],
        workspace_size: int,
        window_left: int = -1,
        enable_pdl: bool = None,
        out: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        key_block_scales: Optional[torch.Tensor] = None,
        value_block_scales: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        uses_shared_paged_kv_idx: bool = True,
        lse: Optional[torch.Tensor] = None,
        bf16q_fp8kv_transform_mode: int = 0,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty_like(query)
        if self._sm_count is None:
            self._sm_count = get_device_sm_count(query.device)

        bmm1_scale = _get_trtllm_gen_bmm1_scale_arg(bmm1_scale, None, query.device)
        if isinstance(bmm2_scale, torch.Tensor):
            assert bmm2_scale.dtype == torch.float32

        assert len(query.size()) == 4
        batch_size = query.size(0)
        max_q_len = query.size(1)
        query = query.flatten(0, 1)  # [B*S, H, D]

        if lse is not None:
            check_shape_dtype_device(
                lse, (query.size(0), query.size(1)), torch.float32, query.device, "lse"
            )
            lse_stride_tokens = lse.stride(0)
            lse_stride_heads = lse.stride(1)
        else:
            lse_stride_tokens = 0
            lse_stride_heads = 0

        self._op.trtllm_paged_attention_decode(
            out,
            None,  # fp4 output not supported in wrapper api yet.
            query,  # [B * S, H, D], w/ MTP here so S dim is > 1
            k_cache,
            v_cache,
            workspace_buffer,
            multi_ctas_kv_counter_buffer,
            block_tables,
            seq_lens,
            max_q_len,
            max_seq_len,
            bmm1_scale,
            bmm2_scale,
            -1,  # o_sf_scale
            -1,  # o_sf_vec_size
            0,  # o_sf_start_index
            batch_size,
            window_left,
            0,  # sparse_mla_top_k
            self._sm_count,
            enable_pdl,
            workspace_size,
            sinks,
            None,  # cum_seq_lens_q
            key_block_scales,
            value_block_scales,
            skip_softmax_threshold_scale_factor,
            uses_shared_paged_kv_idx,
            lse,
            1.0,  # lse_scale
            lse_stride_tokens,
            lse_stride_heads,
            False,  # enable_block_sparse_attention
            None,  # sparse_mla_top_k_lens
            bf16q_fp8kv_transform_mode,
            None,  # use_fp16_softmax
        )
        return out

    def _plan(self, *args, **kwargs):
        pass


@functools.cache
def get_trtllm_gen_decode_module(*args):
    uri = get_batch_prefill_uri("trtllm-gen", *args)
    module = TrtllmGenDecodeModule()

    @register_custom_op(
        f"flashinfer::{uri}_ragged_run",
        mutates_args=(
            "float_workspace_buffer",
            "multi_ctas_kv_counter_buffer",
            "int_workspace_buffer",
            "o",
            "maybe_lse",
        ),
    )
    def paged_run(
        float_workspace_buffer: torch.Tensor,
        multi_ctas_kv_counter_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: List[int],
        q: torch.Tensor,
        paged_k_cache: torch.Tensor,
        paged_v_cache: torch.Tensor,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        mask_mode: int,
        layout: int,
        window_left: int,
        enable_pdl: bool,
        maybe_custom_mask: Optional[torch.Tensor],
        maybe_mask_indptr: Optional[torch.Tensor],
        maybe_alibi_slopes: Optional[torch.Tensor],
        maybe_prefix_len_ptr: Optional[torch.Tensor],
        maybe_token_pos_in_items_ptr: Optional[torch.Tensor],
        maybe_max_item_len_ptr: Optional[torch.Tensor],
        logits_soft_cap: float,
        sm_scale: float,
        scale_q: Optional[torch.Tensor],
        scale_k: Optional[torch.Tensor],
        scale_v: Optional[torch.Tensor],
        rope_scale: float,
        rope_theta: float,
        token_pos_in_items_len: int,
        workspace_size: int,
        paged_kv_cache: Optional[torch.Tensor] = None,
        num_qo_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        block_tables: Optional[torch.Tensor] = None,
        kv_lens_buffer: Optional[torch.Tensor] = None,
        page_size: Optional[int] = None,
        max_kv_len: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        key_block_scales: Optional[torch.Tensor] = None,
        value_block_scales: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        uses_shared_paged_kv_idx: bool = True,
        bf16q_fp8kv_transform_mode: int = 0,
    ) -> None:
        assert paged_kv_cache is not None
        assert num_qo_heads is not None
        assert num_kv_heads is not None
        assert block_tables is not None
        assert kv_lens_buffer is not None
        assert page_size is not None
        assert max_kv_len is not None
        assert enable_pdl is not None
        assert workspace_size > 0, "workspace_size must be greater than 0"
        o = module._paged_run(
            q.contiguous(),  # NOTE(Siyuan): without contiguous, the result is incorrect
            paged_k_cache,
            paged_v_cache,
            float_workspace_buffer,
            multi_ctas_kv_counter_buffer,
            block_tables,
            kv_lens_buffer,
            max_kv_len,
            sm_scale,
            scale_v if scale_v is not None else 1.0,  # bmm2 scale
            workspace_size,
            window_left,
            enable_pdl,
            out=o,
            sinks=sinks,
            key_block_scales=key_block_scales,
            value_block_scales=value_block_scales,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
            uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
            lse=maybe_lse,
            bf16q_fp8kv_transform_mode=bf16q_fp8kv_transform_mode,
        )

    @register_fake_op(f"flashinfer::{uri}_paged_run")
    def _fake_paged_run(
        float_workspace_buffer: torch.Tensor,
        multi_ctas_kv_counter_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: List[int],
        q: torch.Tensor,
        paged_k_cache: torch.Tensor,
        paged_v_cache: torch.Tensor,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        mask_mode: int,
        layout: int,
        window_left: int,
        enable_pdl: bool,
        maybe_custom_mask: Optional[torch.Tensor],
        maybe_mask_indptr: Optional[torch.Tensor],
        maybe_alibi_slopes: Optional[torch.Tensor],
        maybe_prefix_len_ptr: Optional[torch.Tensor],
        maybe_token_pos_in_items_ptr: Optional[torch.Tensor],
        maybe_max_item_len_ptr: Optional[torch.Tensor],
        logits_soft_cap: float,
        sm_scale: float,
        scale_q: Optional[torch.Tensor],
        scale_k: Optional[torch.Tensor],
        scale_v: Optional[torch.Tensor],
        rope_scale: float,
        rope_theta: float,
        token_pos_in_items_len: int,
        workspace_size: int,
        paged_kv_cache: Optional[torch.Tensor] = None,
        num_qo_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        block_tables: Optional[torch.Tensor] = None,
        kv_lens_buffer: Optional[torch.Tensor] = None,
        page_size: Optional[int] = None,
        max_kv_len: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        key_block_scales: Optional[torch.Tensor] = None,
        value_block_scales: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        uses_shared_paged_kv_idx: bool = True,
        bf16q_fp8kv_transform_mode: int = 0,
    ) -> None:
        pass

    # Register the module.
    #
    # Note that plan is not part of model logic. It should not be included in
    # Cuda Graph or torch.compile. So, we don't provide a torch library for plan.
    return SimpleNamespace(
        plan=module._plan,
        paged_run=paged_run,
    )


@flashinfer_api(trace=trtllm_batch_decode_trace_dispatch)
def trtllm_batch_decode_with_kv_cache(
    query: torch.Tensor,
    kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    bmm1_scale: Union[float, torch.Tensor] = 1.0,
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    window_left: int = -1,
    out: Optional[Union[torch.Tensor, FP4Tensor]] = None,
    out_dtype: Optional[Union[torch.dtype, str]] = None,
    o_sf_scale: Optional[float] = None,
    o_sf_vec_size: Optional[int] = None,
    sinks: Optional[List[torch.Tensor]] = None,
    kv_layout: str = "HND",
    enable_pdl: Optional[bool] = None,
    backend: str = "auto",
    q_len_per_req: Optional[int] = 1,
    o_scale: Optional[float] = 1.0,
    mask: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    cum_seq_lens_q: Optional[torch.Tensor] = None,
    skip_softmax_threshold_scale_factor: Optional[float] = None,
    kv_cache_sf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    uses_shared_paged_kv_idx: bool = True,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    bmm1_scale_log2: Optional[torch.Tensor] = None,
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
    enable_block_sparse_attention: bool = False,
    cp_world: int = 1,
    cp_rank: int = 0,
    causal_seqlens_kv_global: Optional[torch.Tensor] = None,
    bf16q_fp8kv_transform_mode: Optional[Literal["k_only", "separate_kv"]] = None,
    request_order: Optional[torch.Tensor] = None,
    request_order_plan: Optional[Any] = None,
    sparse_top_k: int = 0,
    length_aware_schedule: bool = False,
) -> Union[
    torch.Tensor, FP4Tensor, Tuple[Union[torch.Tensor, FP4Tensor], torch.Tensor]
]:
    """
    Parameters
    ----------
    query : torch.Tensor
        query tensor with shape [num_tokens, num_heads, head_dim], num_tokens = total query tokens in the batch.

    kv_cache : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If kv_cache is a single tensor, it should be a tensor with shape [num_pages, 1 or 2, num_kv_heads, page_size, head_dim] if :attr:`kv_layout` is ``HND``,
        or [num_pages, 1 or 2, page_size, num_kv_heads, head_dim] if :attr:`kv_layout` is ``NHD``.
        If kv_cache is a tuple of two tensors, it should be a tuple of two tensors with shape [num_pages, num_kv_heads, page_size, head_dim] if :attr:`kv_layout` is ``HND``,
        or [num_pages, page_size, num_kv_heads, head_dim] if :attr:`kv_layout` is ``NHD``.
        The first tensor is the key cache, and the second tensor is the value cache.

        **Contiguity requirements (trtllm-gen backend):**

        - The ``head_dim`` (last dim) **must** have stride 1. This is a TMA hardware constraint.
        - The head and batch/page dims can have arbitrary strides.

    workspace_buffer : torch.Tensor
        Workspace used for trtllm-gen softmax stats/scratch or xqa scratch.
        The workspace holds LSE statistics only when ``lse`` or ``return_lse`` is used.
        The statistics take
        ``8 * num_qo_heads * batch_size * round_up(max_q_len, 256)`` bytes plus a 1 MiB guard.
        The remaining space holds partial results when a KV sequence is split across CTAs
        and reduced through global memory. For the default one-wave split, the shipped
        kernels need at most ``num_sms * 128 * (8 + 2 * min(head_dim, 256))`` bytes for
        those partial results (4.8 MiB for head dim 128 on 148 SMs).

        The opt-in multi-wave split can require more space. If it does not fit,
        decode retries with the default split. An undersized workspace for the
        default split raises ``RuntimeError``.

    block_tables : torch.Tensor
        Page table of kv cache. Must be contiguous for the ``trtllm-gen`` backend.
        When ``uses_shared_paged_kv_idx`` is True (default): shape ``[batch_size, max_num_pages_per_seq]``.
        When ``uses_shared_paged_kv_idx`` is False: shape ``[batch_size, 2, max_num_pages_per_seq]``
        where dim 1 distinguishes K (0) and V (1) page indices.
        When ``enable_block_sparse_attention`` is True: shape
        ``[num_kv_heads, batch_size, max_num_pages_per_seq]`` (contiguous), where each row holds
        the page indices *selected* for that (kv head, sequence) pair, packed densely at the
        front of the row in ascending original order; the remaining entries are ignored.

    seq_lens : torch.Tensor
        A uint32 1D tensor indicating the kv sequence length of each prompt. shape: ``[batch_size]``. Must be contiguous for the ``trtllm-gen`` backend.
        When ``enable_block_sparse_attention`` is True: shape ``[num_kv_heads, batch_size]``
        (contiguous), holding the number of *surviving* kv tokens per (kv head, sequence) pair
        after dropping the non-selected pages. Since selected pages are packed in ascending
        order, only the final selected page of a row may be partially filled.

    max_seq_len : int
        max sequence length for kv_cache

    bmm1_scale : Union[float, torch.Tensor]
        Fused scale for bmm1 input.
        When using the trtllm-gen backend, it can be a torch.Tensor with dtype torch.float32 on the device of ``query``.

    bmm1_scale_log2 : Optional[torch.Tensor] = None
        Optional precomputed log2-form bmm1 scale for ``trtllm-gen``. When provided,
        this single-element FP32 device tensor is passed directly to the FFI and takes precedence over
        tensor ``bmm1_scale``, avoiding the internal ``bmm1_scale * log2e`` CUDA kernel.

    bmm2_scale : Union[float, torch.Tensor]
        fused scale for bmm2 input.
        when using trtllm-gen backend, it can be a torch.Tensor with dtype torch.float32 on the device of ``query``.

    window_left : int = -1
        The left (inclusive) window size for the attention window, when set to ``-1``, the window
        size will be set to the full length of the sequence. Defaults to ``-1``.

    out :  Optional[Union[torch.Tensor, FP4Tensor]] = None
        output tensor, if not provided, will be allocated with ``out_dtype``, if ``out_dtype`` is not provided, will use the type of ``query``.
        With the ``trtllm-gen`` backend it must be contiguous; the output allocated when it is not provided is contiguous whatever the strides of ``query``.

    out_dtype : Optional[Union[torch.dtype, str]] = None
        output dtype, if not provided, will use the type of ``out`` when given, otherwise the type of ``query``.
        For nvfp4, use string ``nvfp4``.

    o_sf_scale : Optional[float] = None
        scale for nvfp4 output tensor scale factor.

    o_sf_vec_size : Optional[int] = None
        vector size for nvfp4 output tensor scale factor.

    sinks : Optional[List[torch.Tensor]] = None
        additional value per head in the denominator of the softmax. Must be contiguous for the ``trtllm-gen`` backend.

    kv_layout : str = "HND"
        The layout of the input k/v tensors, could be either ``NHD`` or ``HND``.
        Defaults to ``HND``.
        For the trtllm-gen backend with NVFP4 KV cache, using ``NHD`` will trigger an
        automatic transpose and ``.contiguous()`` copy of both the KV data and block scale
        tensors to convert them to HND layout. This incurs extra memory allocation and
        data copy overhead. Use ``HND`` for better performance.

    enable_pdl : Optional[bool] = None
        Whether to enable Programmatic Dependent Launch (PDL). See https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
        When set to ``None``, PDL is enabled automatically on supported device architectures.

    backend : str = "auto"
        The implementation backend, could be ``auto``/``xqa``/``trtllm-gen`` or
        ``cake``. Defaults to ``auto``. ``cake`` selects the separately versioned
        Cake FMHA product and never participates in automatic backend selection.
        When set to ``auto``, the backend will be chosen based on the device architecture and kernel availability.
        For sm_100 and sm_103 (blackwell architecture), ``auto`` will choose ``trtllm-gen`` backend.
        For sm_90 (hopper architecture) and sm_120/sm_121 (blackwell architecture), ``auto`` will choose ``xqa`` backend.

    q_len_per_req : Optional[int] = 1
        Number of query tokens per request (i.e. speculative-decoding / MTP depth).
        ``query`` is expected to have ``batch_size * q_len_per_req`` rows along its
        leading dimension when ``cum_seq_lens_q`` / ``max_q_len`` are ``None``.
        Defaults to ``1``.

    o_scale : Optional[float] = 1.0
        output scale factor for xqa fp8 output.

    mask : Optional[torch.Tensor] = None
        causal attention mask for xqa speculative decoding.

    max_q_len: Optional[int] = None
        The maximum query sequence length across all requests when using variable-length queries.
        Only supported by trtllm-gen backend. Must be provided together with ``cum_seq_lens_q``.
        When None, all requests use uniform query length specified by ``q_len_per_req``.

    cum_seq_lens_q : Optional[torch.Tensor] = None
        Cumulative query sequence lengths for variable-length query support, shape: ``[batch_size + 1]``, dtype: ``torch.int32``. Must be contiguous.
        Only supported by trtllm-gen backend. Must be provided together with ``max_q_len``.
        When None, all requests use uniform query length specified by ``q_len_per_req``.

    skip_softmax_threshold_scale_factor: Optional[float] = None
        threshold scale factor for skipping softmax operations.
        Providing a value for this parameter enables skip-softmax sparsity as described in: https://arxiv.org/abs/2512.12087
        If no value is provided, then standard attention is used.
        Setting the threshold to a higher value generally increases kernel performance at the cost of accuracy degradation.
        The actual threshold value equals the provided threshold_scale_factor divided by the context length.

    kv_cache_sf : Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        Per-block scale factors for NVFP4 KV cache, as a tuple of ``(k_scales, v_scales)``.
        Each scale tensor has shape ``[num_pages, num_kv_heads, page_size, head_dim // 16]``
        in HND layout, with dtype ``torch.float8_e4m3fn``.

        **Contiguity requirements (trtllm-gen backend):**

        - The last two dims (``page_size``, ``head_dim // 16``) **must** be contiguous
          (i.e., ``stride[-1] == 1`` and ``stride[-2] == head_dim // 16``). This is because
          the kernel reshapes them into ``(16, page_size * head_dim / 16 / 16)`` to satisfy
          TMA's 16-byte box width minimum.
        - The head and batch/page dims can have arbitrary strides.

    uses_shared_paged_kv_idx : bool = True
        Whether the K and V page indices are shared as a unified index.
        True (default) uses vLLM/FlashInfer layout with a 2D page table.
        False uses TRT-LLM layout with a 3D page table ``[batch_size, 2, max_num_pages_per_seq]``.

    lse : Optional[torch.Tensor] = None
        Optional pre-allocated buffer for the Log-Sum-Exp (LSE) output, supported
        by the ``trtllm-gen`` and ``cake`` backends. Must have shape ``[num_tokens, num_qo_heads]``
        and dtype ``torch.float32``. If provided, the tensor is filled regardless of
        :attr:`return_lse`. If ``return_lse`` is True and this is None, a buffer will
        be allocated internally.

    return_lse : bool = False
        Whether to return the Log-Sum-Exp (LSE) values. Supported by the
        ``trtllm-gen`` and ``cake`` backends. When True, the function returns a tuple
        ``(out, lse)`` where ``lse`` has shape ``[num_tokens, num_qo_heads]`` and
        dtype ``torch.float32``.

    multi_ctas_kv_counter_buffer : Optional[torch.Tensor] = None
        Optional separate counter buffer for ``trtllm-gen`` multi-CTA KV mode.
        For non-DCP calls routed to ``trtllm-gen``, omitting the counter
        caches a zero-initialized buffer on the supplied ``workspace_buffer``
        tensor. Reuse the same workspace object and warm up before CUDA graph
        capture with a call that needs at least as much counter capacity as
        the captured call. This avoids a counter fill on each replay. A cache
        miss during capture uses a graph-local buffer. Serialize GPU work that
        shares a workspace, including graph replays. Use an event or stream
        wait when switching streams. Keep the workspace tensor alive until
        the last replay of every graph that uses it has completed.
        DCP Split-KV requires a caller-provided counter buffer.
        When provided, it must be zero-initialized at allocation (e.g. via
        ``torch.zeros``); the kernel self-resets the counters at the end of each
        launch, so it does not need to be re-zeroed between calls.

    enable_block_sparse_attention : bool = False
        Whether to use block-sparse attention with different sparse KV pages per KV head.
        Only supported by the ``trtllm-gen`` backend. When True, ``block_tables`` and
        ``seq_lens`` are extended with a leading ``num_kv_heads`` dimension (see their
        docs above); each KV head only attends to the pages listed in its own row.
        ``max_seq_len`` should be the maximum surviving kv length across all
        (kv head, sequence) pairs (the dense maximum is a safe upper bound).
        Not compatible with sliding window (``window_left != -1``),
        ``skip_softmax_threshold_scale_factor``, or ``uses_shared_paged_kv_idx=False``.

    cp_world : int = 1
        Decode-context-parallel world size. The DCP speculative path is enabled
        only when :attr:`causal_seqlens_kv_global` is provided. Supported values
        are 1, 2, 4, and 8 on SM100/SM103.

    cp_rank : int = 0
        Rank in the DCP group. Rank ``r`` owns global KV positions
        ``r, r + cp_world, ...`` in its compact local paged cache.

    causal_seqlens_kv_global : Optional[torch.Tensor] = None
        Optional contiguous int32 tensor of shape ``[batch_size]`` containing
        each request's global KV prefix length before speculative query row 0.
        When provided, query row ``j`` sees exactly
        ``max(0, floor((S + j - cp_rank) / cp_world) + 1)`` local keys. This
        enables DCP + speculative decoding without a per-row length tensor.

        The native Cake FMHA path requires BF16 Q/O, head dimension 128,
        causal HND paging, ``return_lse=True`` (or a caller-owned ``lse``), and
        head group ratio in ``[1,8]``. BF16 KV uses page size 16 and
        ``q_len_per_req`` in ``{1,2,3,4,5,6,8}``; FP8 e4m3 KV uses page size
        64 and supports the same set.  The route can be selected explicitly
        with ``backend="cake"``. ``bmm1_scale`` is the fused QK
        scale and ``bmm2_scale`` is the FP8 V/output scale (BF16 KV requires
        ``bmm2_scale=1``). LSE is FP32 base-2, matching the existing TRT-LLM
        backend contract. Here ``max_seq_len`` is the maximum compact
        rank-local stored length; it may be zero for an entirely empty rank,
        while ``block_tables`` still supplies one masked physical page slot.
        Long-context BF16 and underfilled FP8 Split-KV routes use
        ``workspace_buffer`` for partials and require a zero-initialized,
        reusable :attr:`multi_ctas_kv_counter_buffer`; the kernel resets those
        completion tickets after every launch. The FP8 route specializes
        split1--4 and short-shard K/V retention in its JIT cache key. Prewarm a
        fixed tensor/layout binding before CUDA Graph capture.

    bf16q_fp8kv_transform_mode : Optional[Literal["k_only", "separate_kv"]] = None
        Transform mode for BF16 query + FP8 E4M3 KV decode. ``None`` selects the
        default separate transformed-K/V cubins and is ignored by other paths.
        ``"k_only"`` selects the optimized K-only transform cubins, and
        ``"separate_kv"`` selects the separate transformed-K/V cubins.

    request_order : Optional[torch.Tensor] = None
        Optional contiguous int32 CUDA tensor of shape ``[batch_size]`` with
        ``request_order[launch_slot] = logical_request_index``. This is
        supported by the SM103 Cake backend for BF16 Q/O, FP8 E4M3 HND K/V,
        head dimension 256, page size 64, 8 query heads, 1 KV head, and
        ``q_len_per_req`` 1 or 6. Its contents may change in place between
        CUDA Graph replays; a null pointer preserves the existing path.

    request_order_plan : Optional[CakeFmhaRequestOrderedDecodePlan] = None
        Optional immutable plan returned by
        :func:`flashinfer.plan_cake_fmha_request_ordered_paged_decode` before
        graph capture. When omitted, request ordering uses a safe single-split
        generated route. Page-table rows must be padded to
        ``4 * ceil(max_seq_len / 256)`` entries. Run one eager invocation with
        the exact tensors and workspace before graph capture so its TMA
        descriptors are initialized; subsequent replays may update only the
        contents of ``request_order`` in place.

    sparse_top_k : int = 0
        Static token-sparse MQA (``trtllm-gen`` backend): each query token attends to
        its own list of at most ``sparse_top_k`` KV tokens, such as a Top-K selection. Each
        query token is its own request over pages of one token, with one KV head. Pass
        ``uses_shared_paged_kv_idx=False`` and ``block_tables`` of shape
        ``[batch_size, 2, sparse_top_k]`` with each token's K and V token indices, and
        ``seq_lens`` with how many leading entries of each list are valid. ``sparse_top_k``
        must be a multiple of 4, the query heads at most 128, and ``batch_size`` at most
        65535. A sliding window, attention sinks and head dim 512 (MLA's, see
        :func:`trtllm_batch_decode_with_kv_cache_mla`) are not supported. ``0``
        (default) disables it.

    length_aware_schedule : bool = False
        ``cake`` backend: run the length-aware stream-K program where one serves
        the call (BF16 Q/KV/O, head dimension 128, 16-token HND pages, 128
        requests of one query token, 32 query heads over 4 KV heads).  It sizes
        each request's work by its own ``seq_lens`` entry instead of
        ``max_seq_len``, which helps a batch whose lengths differ widely; a
        batch of equal lengths gives the default program's output.  Other calls
        and backends ignore it.  ``False`` (default) keeps the default program.

    Returns
    -------
    out : Union[torch.Tensor, FP4Tensor]
        output torch.Tensor or FP4Tensor.
    lse : torch.Tensor, optional
        Only returned when ``return_lse`` is True. Shape ``[num_tokens, num_qo_heads]``
        with dtype ``torch.float32``.
    """
    if request_order is not None and backend != "cake":
        raise ValueError("request_order requires the explicit backend='cake'")
    if request_order_plan is not None and request_order is None:
        raise ValueError("request_order_plan requires a device request_order tensor")
    if request_order is not None and causal_seqlens_kv_global is not None:
        raise ValueError("request_order is not supported by DCP speculative decode")
    if causal_seqlens_kv_global is not None and enable_pdl is True:
        raise ValueError("DCP speculative decode does not support enable_pdl=True")
    enable_pdl = device_support_pdl(query.device) if enable_pdl is None else enable_pdl

    if isinstance(kv_cache, tuple):
        k_cache, v_cache = kv_cache
    else:
        if kv_cache.shape[1] == 1:
            k_cache, v_cache = kv_cache, kv_cache
        else:
            assert kv_cache.shape[1] == 2, (
                "When kv_cache is a single tensor, the second dimension must be 1 or 2"
            )
            # NOTE(Zihao): unbind transforms [num_pages, 2, ...] to ([num_pages, ...], [num_pages, ...])
            # it doesn't change underlying storage
            k_cache, v_cache = kv_cache.unbind(dim=1)

    if sparse_top_k:
        if q_len_per_req != 1 or cum_seq_lens_q is not None:
            raise ValueError("sparse_top_k requires one query token per request")
        # The token-sparse kernels apply neither a sliding window nor sinks.
        if window_left != -1 or sinks is not None:
            raise ValueError(
                "sparse_top_k supports neither a sliding window nor attention sinks"
            )
        if (
            uses_shared_paged_kv_idx
            or block_tables.shape[1:] != (2, sparse_top_k)
            or block_tables.shape[0] < query.shape[0]
            or seq_lens.shape[0] < query.shape[0]
        ):
            raise ValueError(
                "sparse_top_k requires uses_shared_paged_kv_idx=False, block_tables of shape "
                f"[batch_size, 2, {sparse_top_k}] and batch_size seq_lens, got "
                f"{tuple(block_tables.shape)} and {tuple(seq_lens.shape)}"
            )
        page_size = k_cache.shape[-2 if kv_layout == "HND" else -3]
        if page_size != 1 or k_cache.stride(0) != v_cache.stride(0):
            raise ValueError("sparse_top_k needs one-token K and V pages of one stride")
        # The token-sparse kernels address K/V without a head stride: one KV head.
        if k_cache.shape[-3 if kv_layout == "HND" else -2] != 1:
            raise ValueError("sparse_top_k needs one KV head (MQA)")
        # Sparse 512/512 head dims select the MLA kernels (one latent K/V pool).
        if query.shape[-1] == 512:
            raise ValueError(
                "sparse_top_k with head dim 512 is MLA's: use trtllm_batch_decode_with_kv_cache_mla"
            )
        # The kernel copies indices with 16-byte cp.async (four int32s), and its
        # non-persistent launch grid caps the request count at 65535 (as in mla/_core.py).
        if sparse_top_k % 4 or query.shape[0] > 65535:
            raise ValueError(
                "sparse_top_k must be a multiple of 4 and batch_size at most 65535"
            )

    if k_cache.dtype == torch.uint8 or v_cache.dtype == torch.uint8:
        if kv_cache_sf is None:
            raise ValueError("kv_cache_sf must be provided for NVFP4 KV cache.")
    is_nvfp4_kvcache = (
        k_cache.dtype == torch.uint8
        and v_cache.dtype == torch.uint8
        and kv_cache_sf is not None
    )

    k_block_scales = None
    v_block_scales = None
    if is_nvfp4_kvcache:
        if (
            not isinstance(kv_cache_sf, (tuple, list))
            or len(kv_cache_sf) != 2
            or not all(torch.is_tensor(x) for x in kv_cache_sf)
        ):
            raise TypeError(
                "kv_cache_sf must be a tuple/list of two tensors: (k_scales, v_scales)."
            )
        k_block_scales, v_block_scales = kv_cache_sf
        assert (
            k_block_scales.dtype == torch.float8_e4m3fn
            and v_block_scales.dtype == torch.float8_e4m3fn
        ), "kv_cache_sf tensors should be float8 dtype."

    dcp_spec_enabled = causal_seqlens_kv_global is not None
    if not dcp_spec_enabled and (cp_world != 1 or cp_rank != 0):
        raise ValueError(
            "cp_world/cp_rank require causal_seqlens_kv_global to enable the "
            "DCP speculative decode path"
        )
    if dcp_spec_enabled:
        if backend not in ("auto", "trtllm-gen", "cake"):
            raise ValueError(
                "DCP speculative decode is only available through backend='auto', "
                "backend='trtllm-gen', or the explicit Cake FMHA product backend"
            )
        if kv_layout != "HND":
            raise ValueError(
                "DCP speculative decode currently requires kv_layout='HND'"
            )
        if is_nvfp4_kvcache or kv_cache_sf is not None:
            raise ValueError(
                "DCP speculative decode supports BF16 or FP8 e4m3 KV cache, "
                "but not NVFP4 or block scale tensors"
            )
        if q_len_per_req is None:
            raise ValueError("DCP speculative decode requires uniform q_len_per_req")
        if max_q_len is not None or cum_seq_lens_q is not None:
            raise ValueError(
                "DCP speculative decode does not yet support ragged query lengths"
            )
        if window_left != -1 or mask is not None:
            raise ValueError(
                "DCP speculative decode currently supports causal full attention only"
            )
        if sinks is not None:
            raise ValueError(
                "DCP speculative decode does not yet support attention sinks"
            )
        if skip_softmax_threshold_scale_factor is not None:
            raise ValueError("DCP speculative decode does not support skip-softmax")
        if not uses_shared_paged_kv_idx:
            raise ValueError("DCP speculative decode requires a shared K/V page table")
        if enable_block_sparse_attention:
            raise ValueError(
                "DCP speculative decode does not support block-sparse attention"
            )
        if bmm1_scale_log2 is not None:
            raise ValueError(
                "DCP speculative decode takes a host bmm1_scale; bmm1_scale_log2 "
                "device tensors are not yet supported"
            )
        if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
            raise TypeError(
                "DCP speculative decode requires host scalar bmm1/bmm2 scales"
            )
        if o_scale is not None and float(o_scale) != 1.0:
            raise ValueError("DCP speculative decode currently requires o_scale=1.0")
        if o_sf_scale is not None or o_sf_vec_size is not None:
            raise ValueError(
                "DCP speculative decode does not support scaled FP4 output"
            )
        if isinstance(out, FP4Tensor) or out_dtype == "nvfp4":
            raise ValueError("DCP speculative decode requires BF16 output")
        if out_dtype is not None and out_dtype != torch.bfloat16:
            raise ValueError("DCP speculative decode requires out_dtype=torch.bfloat16")
        if not return_lse and lse is None:
            raise ValueError(
                "DCP speculative decode requires return_lse=True or a caller-owned lse buffer"
            )

        num_qo_heads = query.shape[1]
        lse_shape = (query.shape[0], num_qo_heads)
        out = out if out is not None else torch.empty_like(query, dtype=torch.bfloat16)
        lse = (
            lse
            if lse is not None
            else torch.empty(lse_shape, dtype=torch.float32, device=query.device)
        )
        from .cake_dcp import run_dcp_spec_decode

        run_dcp_spec_decode(
            query=query,
            k_cache=k_cache,
            v_cache=v_cache,
            workspace_buffer=workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            causal_seqlens_kv_global=causal_seqlens_kv_global,
            max_local_seq_len=max_seq_len,
            bmm1_scale=float(bmm1_scale),
            bmm2_scale=float(bmm2_scale),
            cp_world=cp_world,
            cp_rank=cp_rank,
            q_len_per_req=q_len_per_req,
            out=out,
            lse=lse,
            completion_buffer=multi_ctas_kv_counter_buffer,
        )
        return (out, lse) if return_lse else out

    if backend == "auto":
        backend = (
            "trtllm-gen" if get_compute_capability(query.device)[0] == 10 else "xqa"
        )

    if sparse_top_k and backend != "trtllm-gen":
        raise ValueError(
            f"sparse_top_k is only supported by the trtllm-gen backend, got {backend!r}"
        )
    if backend not in ("trtllm-gen", "cake") and bmm1_scale_log2 is not None:
        raise ValueError(
            "bmm1_scale_log2 is only supported when backend is 'trtllm-gen' or 'cake'"
        )
    if enable_block_sparse_attention:
        if backend != "trtllm-gen":
            raise ValueError(
                "enable_block_sparse_attention is only supported by the trtllm-gen "
                f"backend, got backend={backend!r}"
            )
        if window_left != -1:
            raise ValueError(
                "block-sparse attention does not support sliding window "
                "(window_left must be -1)"
            )
        if skip_softmax_threshold_scale_factor is not None:
            raise ValueError(
                "block-sparse attention does not support "
                "skip_softmax_threshold_scale_factor"
            )
    if backend != "trtllm-gen" and bf16q_fp8kv_transform_mode is not None:
        raise ValueError(
            "bf16q_fp8kv_transform_mode is only supported by backend='trtllm-gen'"
        )

    if backend == "xqa":
        # xqa backend doesn't support nvfp4 output
        if out_dtype == "nvfp4" or (out_dtype is None and isinstance(out, FP4Tensor)):
            raise ValueError("xqa backend does not support nvfp4 output")
        if o_sf_scale is not None or o_sf_vec_size is not None:
            raise ValueError("xqa backend does not support o_sf_scale or o_sf_vec_size")
        if max_q_len is not None or cum_seq_lens_q is not None:
            raise ValueError("xqa backend does not support cum_seq_lens_q")
        if not uses_shared_paged_kv_idx:
            raise ValueError(
                "xqa backend does not support uses_shared_paged_kv_idx=False"
            )
        if return_lse or lse is not None:
            raise NotImplementedError(
                "xqa backend does not support return_lse/lse output"
            )

        # Handle out and out_dtype
        if out_dtype is None:
            out_dtype = out.dtype if out is not None else query.dtype
        if out is None:
            out = torch.empty_like(query, dtype=out_dtype)

        # Call xqa_batch_decode_with_kv_cache
        return xqa_batch_decode_with_kv_cache(
            query=query,
            kv_cache=(k_cache, v_cache),
            kv_cache_sf=kv_cache_sf,
            workspace_buffer=workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            window_left=window_left,
            out=out,
            sinks=sinks,
            kv_layout=kv_layout,
            enable_pdl=enable_pdl,
            q_len_per_req=q_len_per_req,
            o_scale=o_scale,
            mask=mask,
        )
    elif backend in ("trtllm-gen", "cake"):
        # Convert NHD layout to HND if necessary
        if kv_layout == "NHD":
            k_cache = k_cache.transpose(-3, -2)
            v_cache = v_cache.transpose(-3, -2)
            if is_nvfp4_kvcache:
                print(
                    "[WARNING] NVFP4 KV cache with NHD layout will be converted to HND, "
                    "incurring extra transpose and contiguous copy overhead. "
                    "Use kv_layout='HND' for better performance."
                )
                k_cache = k_cache.contiguous()
                v_cache = v_cache.contiguous()
                k_block_scales = k_block_scales.transpose(-3, -2).contiguous()
                v_block_scales = v_block_scales.transpose(-3, -2).contiguous()

        if backend == "cake":
            # Route selection needs the finalized output/scales and exact
            # uniform-query shape, so defer module loading until those values
            # have been resolved below.
            run_func = None
        else:
            run_func = get_trtllm_gen_fmha_module().trtllm_paged_attention_decode
        sm_count = get_device_sm_count(query.device)

        if out_dtype == "nvfp4" or (out_dtype is None and isinstance(out, FP4Tensor)):
            assert query.dtype == torch.float8_e4m3fn, (
                "query must be fp8 when out_dtype is nvfp4."
            )
            assert o_sf_scale is not None
            assert o_sf_vec_size in [None, 16], "only o_sf_vec_size = 16 is supported"
            o_sf_vec_size = o_sf_vec_size or 16

            fp4_out_shape = query.shape[:-1] + (ceil_div(query.shape[-1], 2),)

            if isinstance(out, FP4Tensor):
                fp4_out_scale_shape = (
                    out.scale.shape[0],
                    round_up(query.shape[1] * query.shape[2] // o_sf_vec_size, 4),
                )
                out_scale_factor = out.scale
                o_sf_start_index = out.scale_start_index
                out = out.data
                # out_dtype may be None
                out_dtype = out_dtype or "nvfp4"
            elif out is None:
                fp4_out_scale_shape = (
                    round_up(query.shape[0], 128),
                    round_up(query.shape[1] * query.shape[2] // o_sf_vec_size, 4),
                )
                out_scale_factor = torch.empty(
                    fp4_out_scale_shape, dtype=torch.float8_e4m3fn, device=query.device
                )
                o_sf_start_index = 0
                out = torch.empty(fp4_out_shape, dtype=torch.uint8, device=query.device)
            else:
                raise ValueError(f"Invalid out: {out}")

            assert out_dtype == "nvfp4"
            assert isinstance(out, torch.Tensor)

            # Use uint8 as the container dtype to compliant with next fp4 gemm.
            check_shape_dtype_device(
                out, fp4_out_shape, torch.uint8, query.device, "out"
            )

            check_shape_dtype_device(
                out_scale_factor,
                fp4_out_scale_shape,
                torch.float8_e4m3fn,
                query.device,
                "out_scale_factor",
            )

            # Check o_sf_start_index is valid
            if (
                o_sf_start_index < 0
                or o_sf_start_index + out.shape[0] > out_scale_factor.shape[0]
            ):
                raise ValueError(
                    f"o_sf_start_index is out of the valid range of out_scale_factor. "
                    f"o_sf_start_index={o_sf_start_index}, out.shape[0]={out.shape[0]}, "
                    f"out_scale_factor.shape[0]={out_scale_factor.shape[0]}"
                )

        elif isinstance(out_dtype, torch.dtype) or out_dtype is None:
            assert o_sf_scale is None
            assert o_sf_vec_size is None
            out_scale_factor = None
            o_sf_start_index = 0
            if out_dtype is None:
                out_dtype = out.dtype if out is not None else query.dtype
            if out is None:
                if backend == "cake":
                    out = torch.empty_like(query, dtype=out_dtype)
                else:
                    # The kernel writes a packed output even for a permuted query.
                    out = torch.empty(query.shape, dtype=out_dtype, device=query.device)
            if out_dtype not in (query.dtype, torch.float16, torch.bfloat16):
                raise ValueError(f"Unsupported out_dtype: {out_dtype}")
            check_shape_dtype_device(out, query.shape, out_dtype, query.device, "out")
        else:
            raise ValueError(f"Invalid out_dtype: {out_dtype}")

        uses_bf16q_fp8kv = (
            query.dtype == torch.bfloat16
            and k_cache.dtype == torch.float8_e4m3fn
            and v_cache.dtype == torch.float8_e4m3fn
            and out_dtype == torch.bfloat16
        )
        if bf16q_fp8kv_transform_mode is None:
            bf16q_fp8kv_transform_mode_value = (
                _TRTLLM_GEN_BF16Q_FP8KV_TRANSFORM_MODES["separate_kv"]
                if uses_bf16q_fp8kv
                else 0
            )
        else:
            bf16q_fp8kv_transform_mode_value = _get_bf16q_fp8kv_transform_mode(
                bf16q_fp8kv_transform_mode
            )

        bmm1_scale = _get_trtllm_gen_bmm1_scale_arg(
            bmm1_scale, bmm1_scale_log2, query.device
        )
        if isinstance(bmm2_scale, torch.Tensor):
            assert bmm2_scale.dtype == torch.float32

        if q_len_per_req is not None:
            max_q_len = q_len_per_req
            batch_size = query.size(0) // q_len_per_req
        else:
            assert max_q_len is not None
            batch_size = cum_seq_lens_q.size(0) - 1

        num_kv_heads = k_cache.size(-3)
        _check_block_tables_shape(
            block_tables,
            uses_shared_paged_kv_idx,
            block_sparse=enable_block_sparse_attention,
            num_kv_heads=num_kv_heads,
            batch_size=batch_size,
        )
        if enable_block_sparse_attention:
            if seq_lens.shape != (num_kv_heads, batch_size):
                raise ValueError(
                    "block-sparse attention expects seq_lens of shape "
                    f"[num_kv_heads, batch_size] = [{num_kv_heads}, {batch_size}], "
                    f"got {tuple(seq_lens.shape)}"
                )
            if not seq_lens.is_contiguous() or not block_tables.is_contiguous():
                raise ValueError(
                    "block-sparse attention requires contiguous seq_lens and "
                    "block_tables tensors"
                )
        if backend == "trtllm-gen":
            _check_trtllm_gen_fmha_io(
                query.device,
                (
                    ("out", out),
                    ("out_scale_factor", out_scale_factor),
                    ("workspace_buffer", workspace_buffer),
                    ("block_tables", block_tables),
                    ("seq_lens", seq_lens),
                    ("cum_seq_lens_q", cum_seq_lens_q),
                    ("sinks", sinks),
                ),
                (("bmm1_scale", bmm1_scale), ("bmm2_scale", bmm2_scale)),
            )

        num_qo_heads = query.size(1)
        lse_shape = (query.size(0), num_qo_heads)
        if lse is not None:
            check_shape_dtype_device(lse, lse_shape, torch.float32, query.device, "lse")
            lse_stride_tokens = lse.stride(0)
            lse_stride_heads = lse.stride(1)
        elif return_lse:
            lse = torch.empty(lse_shape, dtype=torch.float32, device=query.device)
            lse_stride_tokens = lse.stride(0)
            lse_stride_heads = lse.stride(1)
        else:
            lse_stride_tokens = 0
            lse_stride_heads = 0

        if request_order is not None:
            from .cake_fmha import (
                CakeFmhaRequestOrderedDecodePlan,
                _fallback_cake_fmha_request_ordered_plan,
                _run_cake_fmha_request_ordered_paged_decode,
            )

            if q_len_per_req not in (1, 6) or cum_seq_lens_q is not None:
                raise ValueError(
                    "request-ordered Cake FMHA requires uniform q_len_per_req 1 or 6"
                )
            if (
                kv_layout != "HND"
                or window_left != -1
                or mask is not None
                or sinks is not None
                or k_block_scales is not None
                or v_block_scales is not None
                or enable_block_sparse_attention
                or skip_softmax_threshold_scale_factor not in (None, 1e-30)
            ):
                raise ValueError(
                    "request-ordered Cake FMHA requires causal dense HND paging "
                    "without masks, sinks, block scales, block sparsity, or skip-softmax"
                )
            if enable_pdl is not True:
                raise ValueError("request-ordered Cake FMHA requires enable_pdl=True")
            if o_scale is not None and float(o_scale) != 1.0:
                raise ValueError("request-ordered Cake FMHA requires o_scale=1.0")
            if o_sf_scale is not None or o_sf_vec_size is not None:
                raise ValueError("request-ordered Cake FMHA requires BF16 output")
            if bmm1_scale_log2 is None or not isinstance(bmm2_scale, torch.Tensor):
                raise ValueError(
                    "request-ordered Cake FMHA requires device bmm1_scale_log2 and "
                    "bmm2_scale tensors so replay adds no scale-conversion kernel"
                )
            if request_order_plan is None:
                request_order_plan = _fallback_cake_fmha_request_ordered_plan(
                    batch_size=batch_size,
                    q_len=q_len_per_req,
                    write_lse=lse is not None,
                )
            if not isinstance(request_order_plan, CakeFmhaRequestOrderedDecodePlan):
                raise TypeError(
                    "request_order_plan must be returned by "
                    "plan_cake_fmha_request_ordered_paged_decode"
                )
            if (
                request_order_plan.batch_size != batch_size
                or request_order_plan.q_len != q_len_per_req
                or request_order_plan.write_lse is not (lse is not None)
            ):
                raise ValueError(
                    "request_order_plan does not match batch, q_len, or LSE mode"
                )
            _run_cake_fmha_request_ordered_paged_decode(
                backend="cake",
                query=query,
                key_cache=k_cache,
                value_cache=v_cache,
                out=out,
                lse=lse,
                workspace_buffer=workspace_buffer,
                completion_buffer=multi_ctas_kv_counter_buffer,
                block_tables=block_tables,
                seq_lens=seq_lens,
                request_order=request_order,
                max_seq_len=max_seq_len,
                bmm1_scale_log2=bmm1_scale,
                bmm2_scale=bmm2_scale,
                uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
                plan=request_order_plan,
            )
            return (out, lse) if return_lse else out

        if multi_ctas_kv_counter_buffer is None:
            if backend == "trtllm-gen":
                multi_ctas_kv_counter_buffer = _get_trtllm_gen_workspace_counter_buffer(
                    workspace_buffer,
                    batch_size,
                    num_qo_heads,
                    sm_count,
                    query.device,
                )
            # Cake handles omitted counters after selecting its decode route below.
        else:
            multi_ctas_kv_counter_buffer = (
                _resolve_trtllm_gen_multi_ctas_kv_counter_buffer(
                    multi_ctas_kv_counter_buffer,
                    batch_size,
                    num_qo_heads,
                    sm_count,
                    query.device,
                )
            )

        if backend == "cake" and (query.size(0) == 0 or batch_size == 0):
            # No request has a query token: there is nothing to attend or write,
            # so return before choosing a route or launching a kernel.
            empty_out = (
                out
                if out_dtype != "nvfp4"
                else FP4Tensor(out, out_scale_factor, o_sf_start_index, query.shape)
            )
            if return_lse:
                return empty_out, lse
            return empty_out

        if backend == "cake":
            from .cake_fmha import (
                CakeFmhaAlignedDecodeModule,
                CakeFmhaAlignedHd256DecodeModule,
                CakeFmhaAlignedHd64DecodeModule,
                CakeFmhaAlignedMtpQ32DecodeModule,
                CakeFmhaDecodeProgramModule,
                CakeFmhaSuperNvfp4Module,
                CakeFmhaSuperNvfp4TrtllmGenModule,
                _resolve_cake_fmha_decode_module,
                _run_cake_fmha_aligned_decode,
                _run_cake_fmha_aligned_hd256_decode,
                _run_cake_fmha_aligned_hd64_decode,
                _run_cake_fmha_aligned_mtp_q32_decode,
                _run_cake_fmha_decode_program,
                select_cake_fmha_decode_route,
            )

            if skip_softmax_threshold_scale_factor == 1e-30:
                # The pinned public matrix uses 1e-30 as a numerically inert
                # skip-softmax probe. Both route selection and launch consume
                # the disabled form.
                skip_softmax_threshold_scale_factor = None
            cake_route = select_cake_fmha_decode_route(
                query.device,
                query=query,
                key_cache=k_cache,
                value_cache=v_cache,
                out=out,
                workspace_buffer=workspace_buffer,
                block_tables=block_tables,
                seq_lens=seq_lens,
                batch_size=batch_size,
                q_len=q_len_per_req,
                max_seq_len=max_seq_len,
                window_left=window_left,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                o_scale=o_scale,
                sinks=sinks,
                kv_layout=kv_layout,
                uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
                cum_seq_lens_q=cum_seq_lens_q,
                key_block_scales=k_block_scales,
                value_block_scales=v_block_scales,
                skip_softmax_threshold_scale_factor=(
                    skip_softmax_threshold_scale_factor
                ),
                enable_block_sparse_attention=enable_block_sparse_attention,
                lse=lse,
                multi_ctas_kv_counter_buffer=multi_ctas_kv_counter_buffer,
                enable_pdl=enable_pdl,
                length_aware_schedule=length_aware_schedule,
                max_q_len=max_q_len,
                mask=mask,
            )
            cake_module, optimized_loaded = _resolve_cake_fmha_decode_module(
                query.device, cake_route
            )
            if isinstance(cake_module, CakeFmhaAlignedDecodeModule):
                # Aligned hd128 q1 decode: a generated in-tree program whose
                # binding takes the kernel's host parameters positionally plus
                # the grid.  The route admits only BF16 / FP16 output in the
                # query dtype without LSE, so ``out`` is the whole result; it
                # needs no workspace or counter buffer and ignores enable_pdl.
                _run_cake_fmha_aligned_decode(
                    cake_module,
                    query=query,
                    key_cache=k_cache,
                    value_cache=v_cache,
                    out=out,
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    bmm1_scale=bmm1_scale,
                )
                return out
            if isinstance(cake_module, CakeFmhaAlignedHd64DecodeModule):
                # Aligned hd64 q1 decode: the generated grouped program (one
                # persistent CTA per (request, KV head) tile) launched with the
                # kernel's host parameters positionally plus the grid.  The
                # route admits only BF16 output in the query dtype without LSE,
                # so ``out`` is the whole result; it needs no workspace or
                # counter buffer and ignores enable_pdl.
                _run_cake_fmha_aligned_hd64_decode(
                    cake_module,
                    query=query,
                    key_cache=k_cache,
                    value_cache=v_cache,
                    out=out,
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    bmm1_scale=bmm1_scale,
                )
                return out
            if isinstance(cake_module, CakeFmhaAlignedHd256DecodeModule):
                # Aligned hd256 q1 decode: one of the generated grouped programs
                # (the persistent program, or a cluster of 2 / 4 CTAs per
                # (request, KV head) tile) launched with the kernel's host
                # parameters positionally plus the grid.  The route admits only
                # BF16 output in the query dtype without LSE, so ``out`` is the
                # whole result; it needs no workspace or counter buffer and
                # ignores enable_pdl.
                _run_cake_fmha_aligned_hd256_decode(
                    cake_module,
                    query=query,
                    key_cache=k_cache,
                    value_cache=v_cache,
                    out=out,
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    bmm1_scale=bmm1_scale,
                )
                return out
            if isinstance(cake_module, CakeFmhaAlignedMtpQ32DecodeModule):
                # Aligned speculative decode (1 to 4 query tokens per request):
                # the generated grouped program (a cluster of 2 CTAs per
                # (request, KV head) tile, whose 32-row query tile holds every
                # token of the KV head's query heads) launched with the kernel's
                # host parameters positionally plus the grid.  The route admits
                # only BF16 output in the query dtype without LSE, so ``out`` is
                # the whole result; it needs no workspace or counter buffer and
                # ignores enable_pdl.
                _run_cake_fmha_aligned_mtp_q32_decode(
                    cake_module,
                    query=query,
                    key_cache=k_cache,
                    value_cache=v_cache,
                    out=out,
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    bmm1_scale=bmm1_scale,
                )
                return out
            if isinstance(cake_module, CakeFmhaDecodeProgramModule):
                # A generated decode program: the host computes every argument
                # of its binding from host scalars and views of the caller's
                # tensors (device scales stay on the device), so the launch
                # reads nothing back and can be captured in a CUDA graph.
                _run_cake_fmha_decode_program(
                    cake_module,
                    query=query,
                    key_cache=k_cache,
                    value_cache=v_cache,
                    out=out,
                    workspace_buffer=workspace_buffer,
                    counter_buffer=multi_ctas_kv_counter_buffer,
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    max_seq_len=max_seq_len,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    sinks=sinks,
                    lse=lse,
                    key_block_scales=k_block_scales,
                    value_block_scales=v_block_scales,
                    sm_count=sm_count,
                )
                if return_lse:
                    return out, lse
                return out
            if not optimized_loaded:
                # compat_v1 takes host scalar scales; only the optimized
                # scale-pointer specialization preserves the device binding.
                if isinstance(bmm1_scale, torch.Tensor):
                    bmm1_scale = float(bmm1_scale.item()) / log2e
                if isinstance(bmm2_scale, torch.Tensor):
                    bmm2_scale = float(bmm2_scale.item())
            if multi_ctas_kv_counter_buffer is None and isinstance(
                cake_module, CakeFmhaSuperNvfp4TrtllmGenModule
            ):
                # Supply a fresh counter for Cake's TRTLLM-Gen kernels.
                multi_ctas_kv_counter_buffer = (
                    _resolve_trtllm_gen_multi_ctas_kv_counter_buffer(
                        None, batch_size, num_qo_heads, sm_count, query.device
                    )
                )
            if multi_ctas_kv_counter_buffer is None and not isinstance(
                cake_module, CakeFmhaSuperNvfp4Module
            ):
                # Allocate a fresh zero-initialized buffer when the caller passes
                # none. Cake's on-device load-balanced route keeps its self-resetting
                # split-KV counters here too, so size it for the larger of the
                # two contracts, and allocate it last: the zero-fill is the
                # first GPU activity of the call, and every host step between
                # it and the launch would otherwise sit on the stream. Callers
                # in steady state pass their own buffer or capture a graph.
                from .cake_fmha import cake_fmha_balanced_counter_bytes

                multi_ctas_kv_counter_buffer = torch.zeros(
                    max(
                        get_trtllm_gen_multi_ctas_kv_counter_bytes(
                            batch_size, num_qo_heads, sm_count
                        ),
                        cake_fmha_balanced_counter_bytes(sm_count),
                    ),
                    dtype=torch.uint8,
                    device=query.device,
                )
            run_func = cake_module.cake_paged_attention_decode

        run_args = [
            out,
            out_scale_factor,
            query,
            k_cache,
            v_cache,
            workspace_buffer,
            multi_ctas_kv_counter_buffer,
            block_tables,
            seq_lens,
            max_q_len,
            max_seq_len,
            bmm1_scale,
            bmm2_scale,
            o_sf_scale or -1.0,
            o_sf_vec_size or -1,
            o_sf_start_index,
            batch_size,
            window_left,
            sparse_top_k,
            sm_count,
            enable_pdl,
            workspace_buffer.numel() * workspace_buffer.element_size(),
            sinks,
            cum_seq_lens_q,
            k_block_scales,
            v_block_scales,
            skip_softmax_threshold_scale_factor,
            uses_shared_paged_kv_idx,
            lse,
        ]
        if backend != "cake":
            run_args.append(1.0)  # lse_scale
        run_args.extend(
            [
                lse_stride_tokens,
                lse_stride_heads,
                enable_block_sparse_attention,
                None,  # sparse_mla_top_k_lens
            ]
        )
        if backend != "cake":
            run_args.extend(
                (
                    bf16q_fp8kv_transform_mode_value,
                    None,  # use_fp16_softmax
                )
            )
        run_func(*run_args)

        result_out = (
            out
            if out_dtype != "nvfp4"
            else FP4Tensor(out, out_scale_factor, o_sf_start_index, query.shape)
        )
        if return_lse:
            return result_out, lse
        return result_out
    else:
        raise KeyError(f"Backend {backend} not supported")


# xqa uses NHD layout
@flashinfer_api(trace=xqa_batch_decode_trace)
def xqa_batch_decode_with_kv_cache(
    query: torch.Tensor,
    kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    bmm1_scale: Union[float, torch.Tensor] = 1.0,
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    kv_layout: str = "NHD",
    enable_pdl: bool = None,
    q_len_per_req: Optional[int] = 1,
    o_scale: Optional[float] = 1.0,
    mask: Optional[torch.Tensor] = None,
    kv_cache_sf: Union[
        torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]
    ] = None,
    q_cu_seq_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Parameters
    ----------
    query : torch.Tensor
        query tensor with shape [num_tokens, num_heads, head_dim], num_tokens = batch_size * q_len_per_request,
        or sum of per-request draft lengths when :attr:`q_cu_seq_lens` is given (ragged Q)

    kv_cache : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If kv_cache is a single tensor, it should be a tensor with shape [num_pages, 1 or 2, page_size, num_kv_heads, head_dim] if :attr:`kv_layout` is ``NHD``,
        or [num_pages, 1 or 2, num_kv_heads, page_size, head_dim] if :attr:`kv_layout` is ``HND``.
        If kv_cache is a tuple of two tensors, it should be a tuple of two tensors with shape [num_pages, page_size, num_kv_heads, head_dim] if :attr:`kv_layout` is ``NHD``,
        or [num_pages, num_kv_heads, page_size, head_dim] if :attr:`kv_layout` is ``HND``.

    workspace_buffer : torch.Tensor. Must be initialized to 0 for its first use.
        workspace

    block_tables : torch.Tensor
        page_table of kv cache, [batch_size, num_pages]

    seq_lens : torch.Tensor
        A uint32 1D tensor indicating the kv sequence length of each prompt. shape: ``[batch_size]``

    max_seq_len : int
        max sequence length for kv_cache

    bmm1_scale : Union[float, torch.Tensor]
        fused scale for bmm1 input.

    bmm2_scale : Union[float, torch.Tensor]
        fused scale for bmm2 input.

    window_left : int = -1
        The left (inclusive) window size for the attention window, when set to ``-1``, the window
        size will be set to the full length of the sequence. Defaults to ``-1``.
        On SM90 with fp8 KV cache, speculative decode with a non-negative window
        runs on the generic kernel instead of the Hopper fp8 kernel (see
        :func:`flashinfer.xqa.xqa`).

    out :  Optional[torch.Tensor] = None
        output tensor, if not provided, will be allocated with ``query.dtype``.

    sinks : Optional[torch.Tensor] = None
        additional value per head in the denominator of the softmax.

    kv_layout : str
        The layout of the kv cache. Can be either ``NHD`` or ``HND``. Defaults to ``NHD``.

    enable_pdl : bool
        Whether to enable Programmatic Dependent Launch (PDL). See https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
        Only supported for >= sm90, and currently only for FA2, CUDA core, and trtllm-gen decode.

    q_len_per_req : Optional[int] = 1
        Number of query tokens per request (i.e. speculative-decoding / MTP depth).
        ``query`` is expected to have ``batch_size * q_len_per_req`` rows along its
        leading dimension.  Defaults to ``1``.

    o_scale : Optional[float] = 1.0
        output scale factor for fp8 output.

    mask : Optional[torch.Tensor] = None
        draft-block attention mask for xqa speculative decoding.

    kv_cache_sf : Optional[torch.Tensor] = None
        KV cache scaling factors. Must be provided when an NVFP4 KV cache is used.

    q_cu_seq_lens : Optional[torch.Tensor] = None
        cumulative draft lengths [batch_size + 1] (int32, on device) enabling
        ragged Q: requests may have different draft lengths. When given,
        query/out stay packed as [total_q_tokens, num_heads, head_dim],
        q_len_per_req must be the maximum draft length, and mask rows are
        packed by the same cumulative offsets. On SM90 with fp8 KV cache,
        speculative decode runs on the generic kernel instead of the Hopper
        fp8 kernel (see :func:`flashinfer.xqa.xqa`).

    Returns
    -------
    out : torch.Tensor
        output torch.Tensor.
    """
    enable_pdl = device_support_pdl(query.device) if enable_pdl is None else enable_pdl

    if isinstance(kv_cache, tuple):
        k_cache, v_cache = kv_cache
    else:
        if kv_cache.shape[1] == 1:
            k_cache, v_cache = kv_cache, kv_cache
        else:
            assert kv_cache.shape[1] == 2, (
                "When kv_cache is a single tensor, the second dimension must be 1 or 2"
            )
            # NOTE(Zihao): unbind transforms [num_pages, 2, ...] to ([num_pages, ...], [num_pages, ...])
            # it doesn't change underlying storage
            k_cache, v_cache = kv_cache.unbind(dim=1)

    k_cache_sf = None
    v_cache_sf = None
    if kv_cache_sf is not None:
        if isinstance(kv_cache_sf, tuple):
            k_cache_sf, v_cache_sf = kv_cache_sf
        else:
            assert kv_cache_sf.shape[1] == 2, (
                "When kv_cache is a single tensor, the second dimension must be 1 or 2"
            )
            # NOTE(Zihao): unbind transforms [num_pages, 2, ...] to ([num_pages, ...], [num_pages, ...])
            # it doesn't change underlying storage
            k_cache_sf, v_cache_sf = kv_cache_sf.unbind(dim=1)

    sm_count = get_device_sm_count(query.device)

    # Extract shape parameters based on layout
    if kv_layout == "NHD":
        # NHD: [num_pages, page_size, num_kv_heads, head_dim] for ordinary KV cache
        # or [num_pages, page_size, num_kv_heads, head_dim// 2] for NVFP4 KV cache with packed head dim
        page_size = k_cache.shape[1]
        num_kv_heads = k_cache.shape[2]
    else:  # HND
        # HND: [num_pages, num_kv_heads, page_size, head_dim] for ordinary KV cache
        # or [num_pages, num_kv_heads, page_size, head_dim// 2] for NVFP4 KV cache with packed head dim
        num_kv_heads = k_cache.shape[1]
        page_size = k_cache.shape[2]

    # query shape: [num_tokens, num_heads, head_dim]
    head_dim = query.shape[-1]

    workspace_u8 = workspace_buffer.view(torch.uint8)
    semaphore = workspace_u8[: 8 * 1024 * 1024]  # reserve 8MB for semaphore
    scratch = workspace_u8[8 * 1024 * 1024 :]
    kv_scale_value = bmm2_scale * o_scale
    q_scale_value = bmm1_scale / kv_scale_value * (head_dim**0.5)

    if q_cu_seq_lens is not None:
        # Ragged Q: query stays packed as [total_q_tokens, num_heads, head_dim]
        # and q_len_per_req is the max draft length across the batch.
        assert q_len_per_req > 1, (
            "q_cu_seq_lens requires q_len_per_req to be the max draft length (> 1)"
        )
        query_new = query
        out_shape_ref = query
    else:
        if q_len_per_req > 1:
            batch_size = query.shape[0] // q_len_per_req
            query = query.view(
                batch_size, q_len_per_req, query.shape[1], query.shape[2]
            )
        query_new = query.unsqueeze(1)
        out_shape_ref = query
    seq_lens_new = seq_lens.unsqueeze(1)
    sinks_new = sinks.reshape(num_kv_heads, -1) if sinks is not None else None

    # Ensure 4D output for xqa (packed 3D stays as-is for ragged Q)
    if out is None:
        out = torch.empty_like(out_shape_ref)
    out_new = out if q_cu_seq_lens is not None else out.unsqueeze(1)

    xqa(
        query_new,
        k_cache,
        v_cache,
        block_tables,
        seq_lens_new,
        out_new,
        scratch,
        semaphore,
        num_kv_heads,
        page_size,
        k_sf_cache=k_cache_sf,
        v_sf_cache=v_cache_sf,
        sinks=sinks_new,
        q_scale=q_scale_value,
        kv_scale=kv_scale_value,
        sliding_win_size=window_left + 1 if window_left >= 0 else 0,
        kv_layout=kv_layout,
        sm_count=sm_count,
        enable_pdl=enable_pdl,
        rcp_out_scale=1.0 / o_scale,
        q_seq_len=q_len_per_req,
        q_cu_seq_lens=q_cu_seq_lens,
        mask=mask,
    )

    return out


def fast_decode_plan(
    self,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    pos_encoding_mode: str = "NONE",
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    q_data_type: Optional[Union[str, torch.dtype]] = None,
    kv_data_type: Optional[Union[str, torch.dtype]] = None,
    data_type: Optional[Union[str, torch.dtype]] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    non_blocking: bool = True,
    fixed_split_size: Optional[int] = None,
    disable_split_kv: bool = False,
    q_len_per_req: int = 1,
    global_override_indptr_cpu: Optional[torch.Tensor] = None,
    *,
    split_kv_headroom: int = 0,
) -> None:
    """
    A faster version of BatchDecodeWithPagedKVCacheWrapper::plan used for FlashInferMultiStepDraftBackend.
    Modifications:
    - Remove unnecessary device-to-device copy for the cuda graph buffers.
    - Remove unnecessary host-to-device copy for the metadata buffers.

    cuDNN uses the regular planner to refresh its KV lengths and block table;
    compatible prepared graphs are still reused. The copy-elision below is
    specific to the FA2/FA3 module, not cuDNN's metadata contract.

    A ``batch_invariant=True`` wrapper replans through its own planner. Under
    ``use_cuda_graph=True`` the page indices are not range-checked, and what the
    replan reads from the device depends on where the other metadata is.
    ``indptr`` on the device is copied to the host at every page size unless
    ``global_override_indptr_cpu``, its host copy, is given. ``last_page_len``
    on the device is copied to the host from page size 2 up, with or without
    ``global_override_indptr_cpu``, and is not read at page size 1 (a request's
    key count is then its page count, so a request without keys has no page);
    ``last_page_len`` on the host is read at every page size. The replan is free
    of device readbacks with ``global_override_indptr_cpu`` given and either
    page size 1 or ``last_page_len`` on the host.

    A wrapper planned for a low-bit KV cache restates ``kv_data_type`` here and
    keeps the ``use_token_head_sf`` and ``v_sf_swizzled`` of its last plan, which
    this function has no argument for.

    Outside CUDA graphs, ``indptr``, ``indices`` and ``last_page_len`` become the
    wrapper's buffers without copying, so they must already be on the wrapper's
    device; a ``ValueError`` is raised otherwise. Use
    :meth:`BatchDecodeWithPagedKVCacheWrapper.plan` to plan with host metadata.

    ``split_kv_headroom`` is that of :meth:`BatchDecodeWithPagedKVCacheWrapper.plan`; pass the same value as to the
    plan this replan refreshes (under CUDA graphs a change, also through ``disable_split_kv`` or ``fixed_split_size``,
    raises ``ValueError``).
    """
    split_kv_headroom = _check_split_kv_headroom(split_kv_headroom, self)
    frozen_split_kv_headroom = _frozen_split_kv_headroom(
        split_kv_headroom, disable_split_kv, fixed_split_size
    )
    if getattr(self, "_batch_invariant", None) is not None:
        return self._plan_batch_invariant(
            indptr,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            pos_encoding_mode=pos_encoding_mode,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            o_data_type=None,
            data_type=data_type,
            sm_scale=sm_scale,
            rope_scale=rope_scale,
            rope_theta=rope_theta,
            non_blocking=non_blocking,
            seq_lens=None,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
            q_len_per_req=q_len_per_req,
            indptr_host=global_override_indptr_cpu,
            fast=self.is_cuda_graph_enabled,
            # nor has it use_token_head_sf / v_sf_swizzled: a replan keeps those of the wrapper's last plan (the KV cache
            # dtype is an argument of this function and is restated)
            keep_format=True,
            # this function has no is_causal: a single token per request is the causal class, and a multi-token replan keeps
            # the mask mode of the wrapper's last plan
            causal=True if q_len_per_req <= 1 else None,
        )
    # Normalized: kernels read these as raw pointers (#5260); no-op when contiguous.
    indptr = indptr.contiguous()
    indices = indices.contiguous()
    last_page_len = last_page_len.contiguous()
    batch_size = len(last_page_len)
    wants_cudnn = self._backend == "cudnn"
    if self._requested_backend == "auto":
        # backend="auto" is resolved per plan (see _plan_impl): decide on this
        # plan's geometry before trusting the module a previous plan() cached.
        q_dtype = canonicalize_torch_dtype(
            q_data_type if q_data_type is not None else data_type or "float16"
        )
        kv_dtype = (
            canonicalize_torch_dtype(kv_data_type)
            if kv_data_type is not None
            else q_dtype
        )
        o_dtype = getattr(self, "_cached_o_data_type", None) or q_dtype
        wants_cudnn = self._auto_prefers_cudnn(
            q_dtype,
            kv_dtype,
            o_dtype,
            head_dim,
            num_qo_heads,
            num_kv_heads,
            batch_size,
            page_size,
            pos_encoding_mode,
            window_left,
            logits_soft_cap,
            q_len_per_req,
            user_block_tables=getattr(self, "_user_block_tables", False),
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
        )
    if (
        wants_cudnn
        or self._cudnn_auto
        or getattr(self, "_use_xqa_mtp_decode", False)
        or (
            self._requested_backend == "auto"
            and self.is_cuda_graph_enabled
            and get_compute_capability(self.device) == (9, 0)
            and (num_qo_heads, num_kv_heads, head_dim, page_size) == (32, 8, 128, 16)
            and (
                (q_len_per_req == 8 and len(last_page_len) in (4, 16, 64))
                or (q_len_per_req == 4 and len(last_page_len) == 16)
            )
        )
    ):
        # XQA needs its KV lengths and block table refreshed by the regular
        # planner too; the FA2 copy-elision path leaves that metadata stale.
        # cuDNN (explicit or auto), and an auto wrapper leaving cuDNN, go
        # through the regular planner, as do graph-mode auto wrappers whose
        # XQA eligibility must be rechecked even after a fallback plan.
        # It refreshes cuDNN's KV lengths and
        # block table (compatible prepared graphs are reused) or builds the
        # FA2/FA3 module the fast path below replans. Call the implementation
        # directly: serving callers replace self.plan with
        # partial(fast_decode_plan, self).
        return self._plan_impl(
            indptr
            if global_override_indptr_cpu is None
            else global_override_indptr_cpu,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            pos_encoding_mode=pos_encoding_mode,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            q_data_type=q_data_type
            if q_data_type is not None
            else data_type or "float16",
            kv_data_type=kv_data_type,
            data_type=data_type,
            o_data_type=getattr(self, "_cached_o_data_type", None),
            sm_scale=sm_scale,
            rope_scale=rope_scale,
            rope_theta=rope_theta,
            non_blocking=non_blocking,
            block_tables=self._block_tables
            if getattr(self, "_user_block_tables", False)
            else None,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
            q_len_per_req=q_len_per_req,
            split_kv_headroom=split_kv_headroom,
        )
    if disable_split_kv and not self.use_tensor_cores:
        raise ValueError(
            "disable_split_kv is not supported by CUDA-core decode; "
            "use use_tensor_cores=True with backend='fa2'."
        )
    if split_kv_headroom and not self.use_tensor_cores:
        raise ValueError(_SPLIT_KV_HEADROOM_CUDA_CORE)
    if (
        _split_kv_headroom_for_fa2_plan(
            split_kv_headroom, getattr(self, "_cached_kv_data_type", None), self.device
        )
        and not disable_split_kv
        and (fixed_split_size is None or fixed_split_size <= 0)
        and head_dim not in _SPLIT_KV_MERGE_HEAD_DIMS
        and getattr(self, "_backend", None) == "fa2"
    ):
        raise ValueError(_split_kv_headroom_head_dim_error(head_dim))
    if q_len_per_req < 1:
        raise ValueError(f"q_len_per_req must be >= 1, got {q_len_per_req}")
    if q_len_per_req > 1 and not self.use_tensor_cores:
        raise ValueError(
            "q_len_per_req > 1 requires tensor-core decode "
            "(use_tensor_cores=True or the trtllm-gen/cute-dsl backend)."
        )
    if q_len_per_req > 1:
        backend = getattr(self, "_backend", "auto")
        if backend == "auto":
            # fast_decode_plan reuses the module cached by plan(); without
            # that resolution the backend gate below cannot be trusted.
            raise ValueError(
                "fast_decode_plan with q_len_per_req > 1 requires a prior "
                "plan() call that resolves the backend."
            )
        if backend == "fa3":
            raise NotImplementedError(
                "q_len_per_req > 1 is currently only supported on the fa2 "
                "tensor-core backend."
            )
    if (
        getattr(self, "_backend", None) == "fa2"
        and getattr(self, "_cached_q_data_type", None) == torch.float8_e4m3fn
        and (
            q_len_per_req != 1
            or num_qo_heads not in [num_kv_heads * g for g in (1, 2, 4, 8)]
        )
    ):
        raise NotImplementedError(
            "The fa2 tensor-core decode takes an e4m3 query only for single-token "
            "requests with 1, 2, 4 or 8 query heads per KV head."
        )
    if self.is_cuda_graph_enabled:
        frozen_q_len = getattr(self, "_q_len_per_req", None)
        if frozen_q_len is not None and frozen_q_len != q_len_per_req:
            raise ValueError(
                "q_len_per_req is part of the frozen cudagraph shape: "
                f"this wrapper was planned with {frozen_q_len}, got "
                f"{q_len_per_req}. Use a separate wrapper per q_len_per_req."
            )
        frozen_headroom = getattr(self, "_split_kv_headroom", None)
        if frozen_headroom is not None and frozen_headroom != frozen_split_kv_headroom:
            raise ValueError(
                _split_kv_headroom_frozen_error(
                    frozen_headroom, frozen_split_kv_headroom
                )
            )
    if not self.is_cuda_graph_enabled:
        # Outside CUDA graphs the metadata tensors become the wrapper's
        # buffers as-is and run() hands their pointers to the kernel, so they
        # must already be on the wrapper's device; plan() is the path that
        # copies host metadata over. Checked before any plan state changes.
        for name, tensor in (
            ("indptr", indptr),
            ("indices", indices),
            ("last_page_len", last_page_len),
        ):
            if tensor.device != self.device:
                raise ValueError(
                    f"{name} must be on the wrapper's device {self.device}, got "
                    f"{tensor.device}; plan host metadata with "
                    "BatchDecodeWithPagedKVCacheWrapper.plan(wrapper, ...)"
                )
    is_causal = q_len_per_req > 1
    self._q_len_per_req = q_len_per_req
    if logits_soft_cap is None:
        logits_soft_cap = 0.0

    # Handle data types consistently
    if data_type is not None:
        if q_data_type is None:
            q_data_type = data_type
        if kv_data_type is None:
            kv_data_type = data_type
    elif q_data_type is None:
        q_data_type = "float16"

    if kv_data_type is None:
        kv_data_type = q_data_type

    if self.use_tensor_cores:
        qo_indptr_host = _get_range_buf(batch_size + 1, "cpu")
        if q_len_per_req > 1:
            qo_indptr_host = qo_indptr_host * q_len_per_req
        # Here we set fixed_split_size to -1 to avoid the assertion error in flashinfer's plan function
        if fixed_split_size is None:
            fixed_split_size = -1

    if self.is_cuda_graph_enabled:
        if batch_size != self._fixed_batch_size:
            raise ValueError(
                "The batch size should be fixed in cudagraph mode, the runtime batch size {} "
                " mismatches the batch size set during initialization {}".format(
                    batch_size, self._fixed_batch_size
                )
            )
        if len(indices) > len(self._paged_kv_indices_buf):
            raise ValueError(
                "The size of indices should be less than or equal to the allocated buffer"
            )
        if self.use_tensor_cores and q_len_per_req > 1:
            self._qo_indptr_buf.copy_(qo_indptr_host, non_blocking=non_blocking)
    else:
        self._paged_kv_indptr_buf = indptr
        self._paged_kv_indices_buf = indices
        self._paged_kv_last_page_len_buf = last_page_len
        if self.use_tensor_cores:
            self._qo_indptr_buf = qo_indptr_host.to(
                self.device, non_blocking=non_blocking
            )

    # Create empty tensors for dtype info if needed
    empty_q_data = torch.empty(
        0,
        dtype=(
            getattr(torch, q_data_type) if isinstance(q_data_type, str) else q_data_type
        ),
        device=self.device,
    )

    empty_kv_cache = torch.empty(
        0,
        dtype=(
            getattr(torch, kv_data_type)
            if isinstance(kv_data_type, str)
            else kv_data_type
        ),
        device=self.device,
    )

    indptr_host = (
        # Normalized: the planner reads this as a raw pointer (#5260).
        global_override_indptr_cpu.contiguous()
        if global_override_indptr_cpu is not None
        else indptr.cpu()
    )

    with torch.cuda.device(self.device):
        if self.use_tensor_cores:
            # ALSO convert last_page_len to CPU
            if page_size == 1:
                # When page size is 1, last_page_len is always 1.
                # Directly construct the host tensor rather than executing a device-to-host copy.
                last_page_len_host = torch.ones(
                    (batch_size,), dtype=torch.int32, device="cpu"
                )
            else:
                last_page_len_host = last_page_len.cpu()

            kv_lens_arr_host = get_seq_lens(indptr_host, last_page_len_host, page_size)

            try:
                # Make sure we pass exactly 22 arguments for fa2 backend and 16 arguments for fa3 backend
                args = [
                    self._float_workspace_buffer,
                    self._int_workspace_buffer,
                    self._pin_memory_int_workspace_buffer,
                    qo_indptr_host,
                    indptr_host,
                    kv_lens_arr_host,
                    batch_size * q_len_per_req,  # total_num_rows
                    batch_size,
                    num_qo_heads,
                    num_kv_heads,
                    page_size,
                    self.is_cuda_graph_enabled,
                    head_dim,
                    head_dim,
                    is_causal,  # causal
                    window_left,
                ]
                if self._backend == "fa2":
                    args.append(fixed_split_size)
                    args.append(disable_split_kv)
                    args.append(0)  # num_colocated_ctas
                    args.append(q_len_per_req)  # uniform_q_len
                    args.append(True)  # fixed_uniform_q_len
                    # This replan reuses the module of the last plan(): gate on its KV dtype, not on the argument.
                    args.append(
                        _split_kv_headroom_for_fa2_plan(
                            split_kv_headroom,
                            getattr(self, "_cached_kv_data_type", None),
                            self.device,
                        )
                    )  # split_kv_headroom
                self._plan_info = self._cached_module.plan(
                    *args,
                )
            except Exception as e:
                raise RuntimeError(f"Error in standard plan: {e}") from e
        else:
            try:
                # Make sure we pass exactly 15 arguments for standard version
                self._plan_info = self._cached_module.plan(
                    self._float_workspace_buffer,
                    self._int_workspace_buffer,
                    self._pin_memory_int_workspace_buffer,
                    indptr_host,
                    batch_size,
                    num_qo_heads,
                    num_kv_heads,
                    page_size,
                    self.is_cuda_graph_enabled,
                    window_left,
                    logits_soft_cap,
                    head_dim,
                    head_dim,
                    empty_q_data,
                    empty_kv_cache,
                )
            except Exception as e:
                raise RuntimeError(f"Error in standard plan: {e}") from e

    self._pos_encoding_mode = pos_encoding_mode
    self._window_left = window_left
    self._logits_soft_cap = logits_soft_cap
    self._sm_scale = sm_scale
    self._rope_scale = rope_scale
    self._rope_theta = rope_theta
    self._split_kv_headroom = frozen_split_kv_headroom
