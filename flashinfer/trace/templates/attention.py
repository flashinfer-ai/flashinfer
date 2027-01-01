# Copyright (c) 2025-2026 by FlashInfer team.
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

"""TraceTemplates for attention operations.

Pick the template whose input schema matches your call site. Rows that share
KV layout / indexing / stage are interchangeable from a consumer's viewpoint;
the backend column indicates which kernel the API wraps.

+---------------------------------+-------------------+---------------------------+-------------------------+---------+-----------------+
| Template                        | Batching          | KV layout                 | Indexing                | Stage   | Backend         |
+=================================+===================+===========================+=========================+=========+=================+
| ``single_decode``               | single request    | contiguous                | none                    | decode  | any (no plan)   |
| ``single_prefill``              | single request    | contiguous                | none                    | prefill | any (no plan)   |
| ``gqa_paged_decode``            | batched, ragged   | paged tuple (k, v)        | kv_indptr + kv_indices  | decode  | FA2/FA3/cuDNN   |
| ``attention_ts_decode``        | batched, ragged   | paged HND tuple/combined  | block tables + seq/qo   | decode  | PrimTS SM100/SM103 |
| ``gqa_paged_prefill``           | batched, ragged   | paged tuple (k, v)        | +qo_indptr              | prefill | FA2/FA3/cuDNN   |
| ``gqa_ragged``                  | batched, ragged   | contiguous                | qo_indptr + kv_indptr   | prefill | FA2/FA3         |
| ``prims_ts_block_sparse``       | batched, fixed    | contiguous BSHD           | BSR/bitmask + summaries | both    | PrimTS SM100a   |
| ``prims_ts_paged_block_sparse`` | batched, fixed    | paged HND tuple/combined  | page table + BSR + bits | both    | PrimTS SM100a   |
| ``mla_paged_decode``            | batched, ragged   | paged MLA (ckv + kpe)     | kv_indptr + kv_indices  | decode  | DeepSeek MLA    |
| ``prims_ts_decode_mla``         | batched, ragged Q | paged MLA (ckv + kpe)     | block tables + qo/seq   | decode  | PrimTS SM100/SM103 |
| ``mla_paged_prefill``           | batched, ragged   | paged MLA (ckv + kpe)     | +qo_indptr              | prefill | DeepSeek MLA    |
| ``dsa_paged``                   | batched           | paged MLA                 | sparse_indices (top-K)  | both    | sparse DSA      |
| ``trtllm_batch_decode``         | batched           | paged, interleaved single | block_tables + seq_lens | decode  | TRT-LLM SM100+  |
| ``trtllm_batch_context``        | batched           | paged, interleaved single | block_tables + cum_*    | prefill | TRT-LLM SM100+  |
| ``cudnn_batch_decode``          | batched           | paged, separate k/v       | block_tables            | decode  | cuDNN (no plan) |
| ``cudnn_batch_prefill``         | batched, var-len  | paged or contiguous       | actual_seq_lens_*       | prefill | cuDNN (no plan) |
+---------------------------------+-------------------+---------------------------+-------------------------+---------+-----------------+
"""

from functools import lru_cache
import math
from typing import Dict, Union

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var
from ._init_helpers import make_paged_kv_indices


mla_swa_decode_trace = TraceTemplate(
    op_type="mla_swa",
    name_prefix="mla_swa_decode",
    description="BF16 Page64 causal latent MLA sliding-window decode on SM90.",
    axes={
        "batch_size": Var(),
        "q_len_per_req": Const(abbrev="sq"),
        "num_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d"),
        "head_dim_v": Const(abbrev="dv", value=1024),
        "num_pages": Var(),
        "page_size": Const(abbrev="ps"),
        "table_width": Var(),
        "workspace_bytes": Var(),
    },
    inputs={
        "query": Tensor(["batch_size", "q_len_per_req", "num_heads", "head_dim_qk"]),
        "kv_cache": Tensor(["num_pages", "page_size", "head_dim_qk"]),
        "workspace_buffer": Tensor(["workspace_bytes"]),
        "block_tables": Tensor(["batch_size", "table_width"]),
        "seq_lens": Tensor(["batch_size"]),
        "window_left": Scalar("int32"),
        "sm_scale": Scalar("float32"),
        "backend": Scalar("string", optional=True),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "q_len_per_req", "num_heads", "head_dim_v"],
            dtype_from="query",
        )
    },
)


def _attention_check(
    reference_outputs,
    actual_outputs,
    *,
    rtol=None,
    atol=None,
    max_mismatch_pct=0.0,
    min_cos_sim=None,
):
    from flashinfer.trace import default_check

    # Matches tests/attention/test_single_prefill.py and related
    # single-request attention unit tests for fp16 inputs.
    rtol = 1e-3 if rtol is None else rtol
    atol = 1e-3 if atol is None else atol
    return default_check(
        reference_outputs,
        actual_outputs,
        rtol=rtol,
        atol=atol,
        max_mismatch_pct=max_mismatch_pct,
        min_cos_sim=min_cos_sim,
    )


# ── GQA paged decode ─────────────────────────────────────────────────────────


@torch.no_grad()
def _gqa_paged_decode_reference(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim = q.shape
    _, page_size, num_kv_heads, _ = k_cache.shape

    output = torch.zeros(
        (batch_size, num_qo_heads, head_dim), dtype=torch.bfloat16, device=q.device
    )
    lse = torch.full(
        (batch_size, num_qo_heads), -float("inf"), dtype=torch.float32, device=q.device
    )

    gqa_ratio = num_qo_heads // num_kv_heads
    k_cache_f32 = k_cache.to(torch.float32)
    v_cache_f32 = v_cache.to(torch.float32)

    for b in range(batch_size):
        page_start = int(kv_indptr[b].item())
        page_end = int(kv_indptr[b + 1].item())
        if page_start >= page_end:
            output[b].zero_()
            continue
        # kv_indices are page IDs. Gather pages first, then flatten the
        # [num_selected_pages, page_size] axis into a single token axis.
        page_ids = kv_indices[page_start:page_end].to(torch.long)
        k_b = k_cache_f32[page_ids].reshape(-1, num_kv_heads, head_dim)
        v_b = v_cache_f32[page_ids].reshape(-1, num_kv_heads, head_dim)
        q_b = q[b].to(torch.float32)  # [num_qo_heads, head_dim]
        for h in range(num_qo_heads):
            kv_h = h // gqa_ratio
            logits = torch.matmul(q_b[h], k_b[:, kv_h].T) * sm_scale
            lse[b, h] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
            attn = torch.softmax(logits, dim=-1)
            output[b, h] = torch.matmul(attn, v_b[:, kv_h]).to(torch.bfloat16)

    return output, lse


def _gqa_paged_decode_init(
    *,
    batch_size: int,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    page_size: int = 16,
    num_pages: int = 0,  # derived: batch_size * num_pages_per_seq
    num_pages_per_seq: int = 4,
    len_indptr: int = 0,
    num_kv_indices: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``BatchDecodeWithPagedKVCacheWrapper.run()``.

    Returns a ``{"plan": ..., "run": ...}`` dict — the wrapper requires
    ``plan(...)`` to be called first with the indptr/indices arrays and
    ``run(...)`` to consume ``q`` and ``paged_kv_cache=(k_cache, v_cache)``.

    Sourced from ``tests/attention/test_batch_decode_kernels.py`` and the
    example call in ``tests/trace/example.py``.
    """
    del num_pages, len_indptr, num_kv_indices  # derived
    torch.manual_seed(seed)
    total_pages = batch_size * num_pages_per_seq
    kv_indptr, kv_indices, kv_last = make_paged_kv_indices(
        batch_size, num_pages_per_seq, page_size, device=device
    )
    q = torch.randn(
        batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_cache = torch.randn(
        total_pages,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    return {
        # plan() signature: indptr, indices, last_page_len, num_qo_heads,
        # num_kv_heads, head_dim, page_size, ...
        "plan": {
            "indptr": kv_indptr,
            "indices": kv_indices,
            "last_page_len": kv_last,
            "num_qo_heads": num_qo_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "page_size": page_size,
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
        },
        "run": {
            "q": q,
            "paged_kv_cache": (k_cache, v_cache),
        },
    }


gqa_paged_decode_trace = TraceTemplate(
    op_type="gqa_paged",
    name_prefix="gqa_paged_decode",
    description=(
        "Batched GQA decode (1 query per seq) with a paged KV cache as a "
        "(k_cache, v_cache) tuple and ragged kv_indptr+kv_indices baked in at "
        "plan() time. Wraps BatchDecodeWithPagedKVCacheWrapper.run()."
    ),
    axes={
        "batch_size": Var(description="Total number of query tokens."),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "num_pages": Var(),
        "page_size": Const(abbrev="ps"),
        "len_indptr": Var(description="Length of kv_indptr array."),
        "num_kv_indices": Var(description="Total number of KV page indices."),
    },
    inputs={
        "q": Tensor(["batch_size", "num_qo_heads", "head_dim"]),
        # k_cache / v_cache come from paged_kv_cache=(k, v)
        "k_cache": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            param="paged_kv_cache",
            tuple_idx=0,
        ),
        "v_cache": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            param="paged_kv_cache",
            tuple_idx=1,
        ),
        "kv_indptr": Tensor(
            ["len_indptr"],
            optional=True,
            description="KV page offsets for each sequence. Set during plan(), not run().",
        ),
        "kv_indices": Tensor(
            ["num_kv_indices"],
            optional=True,
            description="Page IDs for KV cache lookups. Set during plan(), not run().",
        ),
        "sm_scale": Scalar(
            "float32",
            optional=True,
            description="Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run().",
        ),
        "return_lse": Scalar(
            "int32", optional=True, description="Bool: also return LSE."
        ),
    },
    outputs={
        "output": Tensor(["batch_size", "num_qo_heads", "head_dim"], dtype_from="q"),
        "lse": Tensor(
            ["batch_size", "num_qo_heads"],
            optional=True,
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits.",
        ),
    },
    constraints=[
        "len_indptr == batch_size + 1",
        "num_kv_indices == kv_indptr[-1].item()",
    ],
    tags=["stage:decode", "status:verified"],
    reference=_gqa_paged_decode_reference,
    init=_gqa_paged_decode_init,
)


class _BatchDecodePlanTraceTemplate(TraceTemplate):
    """Trace batch-decode planning metadata, including compatibility kwargs."""

    def build_fi_trace_fn(self, fi_api):
        build_definition = super().build_fi_trace_fn(fi_api)

        def fi_trace(save_dir=None, name=None, **kwargs):
            kwargs = dict(kwargs)
            nested_kwargs = kwargs.pop("kwargs", None)
            if isinstance(nested_kwargs, dict):
                kwargs.update(nested_kwargs)
            return build_definition(save_dir=save_dir, name=name, **kwargs)

        return fi_trace


gqa_paged_decode_plan_trace = _BatchDecodePlanTraceTemplate(
    op_type="gqa_paged_plan",
    name_prefix="gqa_paged_decode_plan",
    description=(
        "Batch-decode planning metadata for a paged KV cache, including "
        "query length and explicit causal-mode request."
    ),
    axes={
        "batch_size": Var(description="Number of requests."),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="ps"),
        "len_indptr": Var(description="Length of indptr array."),
        "num_kv_indices": Var(description="Total number of KV page indices."),
        "max_num_blocks_per_seq": Var(
            description="Maximum number of block-table entries per request."
        ),
    },
    inputs={
        "indptr": Tensor(["len_indptr"], dtype="int32"),
        "indices": Tensor(["num_kv_indices"], dtype="int32"),
        "last_page_len": Tensor(["batch_size"], dtype="int32"),
        "num_qo_heads": Scalar("int32"),
        "num_kv_heads": Scalar("int32"),
        "head_dim": Scalar("int32"),
        "page_size": Scalar("int32"),
        "q_len_per_req": Scalar(
            "int32",
            optional=True,
            description="Uniform query tokens per request.",
        ),
        "is_causal": Scalar(
            "bool",
            optional=True,
            description="Whether the planned attention mask is causal.",
        ),
        "pos_encoding_mode": Scalar("string", optional=True),
        "window_left": Scalar("int32", optional=True),
        "window_right": Scalar("int32", optional=True),
        "logits_soft_cap": Scalar("float32", optional=True),
        "q_data_type": Scalar("dtype", optional=True),
        "kv_data_type": Scalar("dtype", optional=True),
        "o_data_type": Scalar("dtype", optional=True),
        "data_type": Scalar("dtype", optional=True),
        "sm_scale": Scalar("float32", optional=True),
        "rope_scale": Scalar("float32", optional=True),
        "rope_theta": Scalar("float32", optional=True),
        "non_blocking": Scalar("bool", optional=True),
        "fixed_split_size": Scalar("int32", optional=True),
        "disable_split_kv": Scalar("bool", optional=True),
        "has_sinks": Scalar(
            "bool",
            optional=True,
            description="Declared presence of attention sinks at every run of the plan.",
        ),
        "seq_lens": Tensor(["batch_size"], dtype="int32", optional=True),
        "block_tables": Tensor(
            ["batch_size", "max_num_blocks_per_seq"],
            dtype="int32",
            optional=True,
        ),
    },
    outputs={},
    constraints=[
        "len_indptr == batch_size + 1",
        "num_qo_heads % num_kv_heads == 0",
    ],
    tags=["stage:decode", "phase:plan", "status:experimental"],
)


# PrimTS block-sparse schemas. One-shot APIs receive the block geometry and
# mask type as call arguments; the reusable wrappers keep them in plan() and
# expose them as optional trace context. Route metadata is shared by every
# template of one sparse format and source mode.

_BLOCK_SPARSE_ROUTE_MODES = tuple(
    (sparse_format, use_proxy_routes)
    for sparse_format in ("bsr", "bitmask")
    for use_proxy_routes in (False, True)
)


def _block_sparse_route_schema(
    sparse_format: str, use_proxy_routes: bool, *, kv_len_axis: str
):
    """Return the axes, inputs, constraints, and name suffix of one route mode."""

    if sparse_format == "bsr":
        axes: dict[str, Var | Const] = {
            "num_q_block_offsets": Var(
                description="Number of BSR row offsets per batch and KV head."
            ),
            "num_block_indices": Var(
                description="Capacity of the runtime KV-block ID tensor."
            ),
        }
        inputs: dict[str, Tensor | Scalar] = {
            "block_indptr": Tensor(
                ["batch_size", "num_kv_heads", "num_q_block_offsets"],
                dtype="int32",
                description="Absolute offsets into block_indices for this call.",
            ),
            "block_indices": Tensor(
                ["num_block_indices"],
                dtype="int32",
                description=(
                    "Runtime KV-block ID capacity; only entries referenced by "
                    "block_indptr are live."
                ),
            ),
        }
        constraints = [
            "num_q_block_offsets == (seq_len_q + q_block_size - 1) // q_block_size + 1"
        ]
    elif sparse_format == "bitmask":
        axes = {
            "num_q_blocks": Var(description="Number of semantic query-block rows."),
            "num_exact_block_words": Var(
                description="Packed exact-block words in each sparse row."
            ),
        }
        inputs = {
            "exact_block_bits": Tensor(
                ["batch_size", "num_kv_heads", "num_q_blocks", "num_exact_block_words"],
                dtype="uint32",
                description=(
                    "LSB-first packed exact-block selections for every query-block row."
                ),
            ),
        }
        constraints = [
            "num_q_blocks == (seq_len_q + q_block_size - 1) // q_block_size",
            "num_exact_block_words == "
            f"((({kv_len_axis} + kv_block_size - 1) // kv_block_size) + 31) // 32",
        ]
    else:
        raise ValueError(f"unsupported sparse format {sparse_format!r}")
    if use_proxy_routes:
        axes["num_kv_blocks"] = Var(
            description="Number of semantic K/V blocks represented by summaries."
        )
        inputs["k_summary"] = Tensor(
            ["batch_size", "num_kv_blocks", "num_kv_heads", "head_dim"],
            description="Per-block mean K vectors for proxy routes.",
        )
        inputs["v_summary"] = Tensor(
            ["batch_size", "num_kv_blocks", "num_kv_heads", "head_dim"],
            description="Per-block mean V vectors for proxy routes.",
        )
        constraints.extend(
            [
                f"num_kv_blocks == ({kv_len_axis} + kv_block_size - 1) // kv_block_size",
                "mask_type is None or mask_type == 'dense'",
            ]
        )
    else:
        constraints.append("mask_type is None or mask_type in ('dense', 'causal')")
    suffix = ""
    if sparse_format != "bsr" or use_proxy_routes:
        suffix = f"_{sparse_format}_proxy" if use_proxy_routes else f"_{sparse_format}"
    return axes, inputs, constraints, suffix


@lru_cache(maxsize=None)
def _prims_ts_sparse_pattern_trace(
    base: TraceTemplate, shared: bool, *, bound: bool
) -> TraceTemplate:
    """Separate the sparse pattern's head axis from the physical KV heads."""
    axes = dict(base.axes)
    inputs = dict(base.inputs)
    axes["pattern_heads_shared"] = Const(abbrev="", value=int(shared))
    if not bound:
        inputs["share_pattern_across_kv_heads"] = Scalar("bool", optional=True)
    if shared:
        axes["num_pattern_heads"] = Const(abbrev="", value=1)
        for name in ("block_indptr", "exact_block_bits"):
            descriptor = inputs.get(name)
            if isinstance(descriptor, Tensor):
                inputs[name] = Tensor(
                    [
                        "num_pattern_heads" if dim == "num_kv_heads" else dim
                        for dim in descriptor.dim_names
                    ],
                    param=descriptor.param,
                    tuple_idx=descriptor.tuple_idx,
                    dtype=descriptor.dtype,
                    optional=descriptor.optional,
                    description="One sparse pattern head shared by all physical KV heads.",
                )
    return TraceTemplate(
        op_type=base.op_type,
        name_prefix=f"{base.name_prefix}{'_shared' if shared else ''}",
        axes=axes,
        inputs=inputs,
        outputs=dict(base.outputs),
        constraints=list(base.constraints),
        tags=list(base.tags),
        description=base.description.replace(
            "per-KV-head", "shared" if shared else "per-KV-head"
        ),
        reference=base.reference,
        check=base.check,
        init=base.init,
    )


def _prims_ts_trace_scale_values(kwargs, names, *, bound):
    """Resolve scale bindings without inspecting device-resident values."""
    from flashinfer.attention.prims_ts.common.scales import normalize_scale

    wrapper = kwargs.get("self") if bound else None
    state = (
        (getattr(wrapper, "plan_state", None) or getattr(wrapper, "config", None))
        if bound
        else None
    )
    device = getattr(state, "device", None)
    if device is None:
        query = kwargs.get("q", kwargs.get("query"))
        device = getattr(query, "device", torch.device("cpu"))
    values = {}
    for name in names:
        planned = getattr(state, name, None)
        value = kwargs.get(name)
        if value is None:
            value = planned
        elif state is not None and isinstance(value, torch.Tensor) != isinstance(
            planned, torch.Tensor
        ):
            raise ValueError(f"{name} must retain its planned float or tensor type")
        if (
            isinstance(value, torch.Tensor)
            and device.type != "cuda"
            and value.device.type in ("cpu", "meta")
        ):
            # CPU/meta inputs describe schemas without running attention. Real
            # CUDA calls retain the runtime scale/device contract below.
            if (
                value.numel() != 1
                or value.ndim > 1
                or value.dtype != torch.float32
                or not value.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous float32 tensor of shape () or (1,)"
                )
            if value.ndim == 0:
                value = value.view(1)
        elif value is not None:
            value = normalize_scale(value, name, device)
        values[name] = value
    return values


class _PrimsTSScaleTraceTemplate(TraceTemplate):
    """Describe independent scale operands and inherit bound plan defaults."""

    def __init__(self, base, names, scale_types, *, bound):
        self._base = base
        self._scale_names = names
        self._bound = bound
        axes, inputs = dict(base.axes), dict(base.inputs)
        self._scale_suffix = ""
        if any(scale_types):
            self._scale_suffix = "_scales_" + "".join(
                "t" if device else "f" for device in scale_types
            )
            axes["global_scale_size"] = Const(
                abbrev="", value=1, description="One global FP32 attention scale."
            )
        for name, device in zip(names, scale_types, strict=True):
            if device:
                inputs[name] = Tensor(
                    ["global_scale_size"],
                    dtype="float32",
                    description=(
                        "Contiguous CUDA FP32 global scale, read on device. "
                        + (
                            "Omitting the run argument inherits plan()'s tensor."
                            if bound
                            else ""
                        )
                    ).rstrip(),
                )
        super().__init__(
            op_type=base.op_type,
            name_prefix=base.name_prefix + self._scale_suffix,
            axes=axes,
            inputs=inputs,
            outputs=dict(base.outputs),
            constraints=list(base.constraints),
            tags=list(base.tags),
            description=base.description,
            reference=base.reference,
            check=base.check,
            init=base.init,
        )

    def definition_name(self, axis_values):
        # Preserve storage-specific names such as packed NVFP4 decode.
        return self._base.definition_name(axis_values) + self._scale_suffix

    def canonical_inputs(self, namespace):
        values = _prims_ts_trace_scale_values(
            namespace, self._scale_names, bound=self._bound
        )
        return {**namespace, **values}

    def build_fi_trace_fn(self, fi_api):
        build = super().build_fi_trace_fn(fi_api)

        def fi_trace(save_dir=None, name=None, **kwargs):
            return build(save_dir=save_dir, name=name, **self.canonical_inputs(kwargs))

        return fi_trace


@lru_cache(maxsize=None)
def _prims_ts_scale_trace_variant(base, names, scale_types, *, bound):
    if not bound and not any(scale_types):
        return base
    return _PrimsTSScaleTraceTemplate(base, names, scale_types, bound=bound)


def _prims_ts_scale_trace(
    base, kwargs, *, names=("softmax_scale", "output_scale"), bound=False
):
    values = _prims_ts_trace_scale_values(kwargs, names, bound=bound)
    scale_types = tuple(isinstance(values[name], torch.Tensor) for name in names)
    return _prims_ts_scale_trace_variant(base, names, scale_types, bound=bound)


def _prims_ts_scale_trace_templates(
    bases, *, names=("softmax_scale", "output_scale"), bound=False
):
    """Publish the same canonical scale variants returned by the dispatcher."""
    return [
        _prims_ts_scale_trace_variant(base, names, scale_types, bound=bound)
        for base in bases
        for scale_types in ((False, False), (False, True), (True, False), (True, True))
    ]


class _PrimsTSRescaleThresholdTraceTemplate(TraceTemplate):
    """Differentiate PrimTS traces that compile a positive rescale threshold."""

    def __init__(self, base: TraceTemplate, softmax_rescale_threshold_log2: float):
        from flashinfer.attention.prims_ts.common.tuning import (
            format_softmax_rescale_threshold_trace_parts,
        )

        self._base = base
        threshold_suffix, threshold_tags, threshold_note = (
            format_softmax_rescale_threshold_trace_parts(softmax_rescale_threshold_log2)
        )
        self._threshold_suffix = threshold_suffix
        super().__init__(
            op_type=base.op_type,
            name_prefix=base.name_prefix + threshold_suffix,
            axes=dict(base.axes),
            inputs=dict(base.inputs),
            outputs=dict(base.outputs),
            constraints=list(base.constraints),
            tags=[*base.tags, *threshold_tags],
            description=base.description + threshold_note,
            reference=base.reference,
            check=base.check,
            init=base.init,
        )

    def definition_name(self, axis_values):
        return self._base.definition_name(axis_values) + self._threshold_suffix


@lru_cache(maxsize=None)
def _prims_ts_rescale_threshold_trace_variant(
    base: TraceTemplate, softmax_rescale_threshold_log2: float
) -> TraceTemplate:
    if softmax_rescale_threshold_log2 == 0.0:
        return base
    return _PrimsTSRescaleThresholdTraceTemplate(base, softmax_rescale_threshold_log2)


def _prims_ts_trace_rescale_threshold(
    kwargs: dict[str, object],
    *,
    state: object = None,
    p_dtype: object = None,
    allow_legacy_kwarg: bool = False,
) -> float:
    """Resolve float32-canonical ``softmax_rescale_threshold_log2`` for tracing."""
    if state is not None:
        raw = getattr(state, "softmax_rescale_threshold_log2", 0.0)
        if type(raw) in (int, float) and raw == 0.0:
            return 0.0
        from flashinfer.attention.prims_ts.common.tuning import (
            canonicalize_softmax_rescale_threshold_log2,
        )

        return canonicalize_softmax_rescale_threshold_log2(
            raw, p_dtype="bf16" if p_dtype is None else p_dtype
        )

    tuning = kwargs.get("tuning")
    legacy = (
        kwargs.get("softmax_rescale_threshold_log2") if allow_legacy_kwarg else None
    )
    if tuning is None and legacy is None:
        return 0.0
    from flashinfer.attention.prims_ts.common.tuning import resolve_attention_tuning

    return resolve_attention_tuning(
        tuning,  # type: ignore[arg-type]
        p_dtype="bf16" if p_dtype is None else p_dtype,
        legacy_softmax_rescale_threshold_log2=legacy,
    )


def _prims_ts_decode_p_dtype(kwargs: dict[str, object]) -> torch.dtype | None:
    """Resolve effective ``P`` MMA dtype for PrimTS paged decode tracing."""
    q = kwargs.get("q")
    q_dtype = q.dtype if isinstance(q, torch.Tensor) else None
    cache = kwargs.get("paged_kv_cache")
    if isinstance(cache, torch.Tensor) and cache.ndim == 5 and cache.shape[1] == 2:
        k_dtype, v_dtype = cache.dtype, cache.dtype
    elif (
        isinstance(cache, (tuple, list))
        and len(cache) == 2
        and isinstance(cache[0], torch.Tensor)
        and isinstance(cache[1], torch.Tensor)
    ):
        k_dtype, v_dtype = cache[0].dtype, cache[1].dtype
    else:
        return q_dtype
    if q_dtype is None:
        return v_dtype
    return q_dtype if (k_dtype == v_dtype and q_dtype != k_dtype) else v_dtype


def _prims_ts_rescale_threshold_trace(
    base: TraceTemplate,
    kwargs: dict[str, object],
    *,
    state: object = None,
    p_dtype: object = None,
    allow_legacy_kwarg: bool = False,
) -> TraceTemplate:
    threshold = _prims_ts_trace_rescale_threshold(
        kwargs,
        state=state,
        p_dtype=p_dtype,
        allow_legacy_kwarg=allow_legacy_kwarg,
    )
    return _prims_ts_rescale_threshold_trace_variant(base, threshold)


def _prims_ts_block_sparse_q_tile_size(
    kwargs: dict[str, object],
    *,
    num_kv_heads: int | None,
    use_block_sparse: bool,
) -> int | None:
    """Select the block-sparse Q tile size for one-shot trace normalization.

    Mirrors ``resolve_plan_block_sizes`` and ``select_block_sparse_q_tile_size``
    in ``flashinfer.attention.prims_ts.variants.block_sparse.common`` without
    pulling the block-sparse variant stack into trace-template imports.
    """
    q_block_size = kwargs.get("q_block_size")
    kv_block_size = kwargs.get("kv_block_size")
    if not use_block_sparse:
        if q_block_size is None:
            q_block_size = 128
        if kv_block_size is None:
            kv_block_size = 128
    if (
        isinstance(q_block_size, bool)
        or not isinstance(q_block_size, int)
        or q_block_size <= 0
    ):
        return None
    if (
        isinstance(kv_block_size, bool)
        or not isinstance(kv_block_size, int)
        or (
            kv_block_size not in (8, 16, 32)
            and (kv_block_size <= 0 or kv_block_size % 64 != 0)
        )
    ):
        return None
    q = kwargs.get("q")
    if not (isinstance(q, torch.Tensor) and q.ndim == 4) or num_kv_heads is None:
        return None
    num_qo_heads = int(q.shape[2])
    if num_kv_heads <= 0 or num_qo_heads % num_kv_heads != 0:
        return None
    heads_q_per_kv = num_qo_heads // num_kv_heads
    if (
        heads_q_per_kv <= 0
        or heads_q_per_kv > 32
        or (heads_q_per_kv & (heads_q_per_kv - 1))
    ):
        return None
    max_q_tile_size = min(
        q_block_size * heads_q_per_kv,
        32 if kv_block_size < 64 else 128,
    )
    for q_tile_size in (128, 64, 32, 16, 8):
        if (
            q_tile_size <= max_q_tile_size
            and q_tile_size % heads_q_per_kv == 0
            and q_block_size % (q_tile_size // heads_q_per_kv) == 0
        ):
            return q_tile_size
    return None


def _prims_ts_block_sparse_rescale_threshold_trace(
    base: TraceTemplate,
    kwargs: dict[str, object],
    *,
    p_dtype: object,
    num_kv_heads: int | None,
    use_block_sparse: bool,
) -> TraceTemplate:
    threshold = _prims_ts_trace_rescale_threshold(
        kwargs,
        p_dtype=p_dtype,
        allow_legacy_kwarg=True,
    )
    if threshold != 0.0:
        q_tile_size = _prims_ts_block_sparse_q_tile_size(
            kwargs,
            num_kv_heads=num_kv_heads,
            use_block_sparse=use_block_sparse,
        )
        if q_tile_size is not None and q_tile_size < 64:
            threshold = 0.0
    return _prims_ts_rescale_threshold_trace_variant(base, threshold)


def _make_prims_ts_block_sparse_trace(
    *,
    sparse_format: str,
    use_proxy_routes: bool,
    wrapper: bool,
    use_block_sparse: bool = True,
) -> TraceTemplate:
    """Describe one contiguous mode: a route frontend, or dense attention."""
    if use_block_sparse:
        route_axes, route_inputs, route_constraints, suffix = (
            _block_sparse_route_schema(
                sparse_format, use_proxy_routes, kv_len_axis="seq_len_kv"
            )
        )
        route_name = "BSR" if sparse_format == "bsr" else "bitmask"
        if use_proxy_routes:
            route_name += " proxy"
    else:
        route_axes, route_inputs, route_constraints, suffix = {}, {}, [], "_dense"
    axes: dict[str, Var | Const] = {
        "batch_size": Var(description="Number of requests."),
        "seq_len_q": Var(description="Fixed query length per request."),
        "seq_len_kv": Var(description="Fixed key/value length per request."),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "num_kv_valid_words": Var(
            description="Number of optional token-validity words per batch."
        ),
    }
    if not wrapper:
        # run() does not receive the plan-owned block geometry, so wrapper traces
        # keep it as optional scalars instead of unresolved Const axes.
        axes["q_block_size"] = Const(abbrev="qb")
        axes["kv_block_size"] = Const(abbrev="kb")
    axes.update(route_axes)
    inputs: dict[str, Tensor | Scalar] = {
        "q": Tensor(["batch_size", "seq_len_q", "num_qo_heads", "head_dim"]),
        "k": Tensor(["batch_size", "seq_len_kv", "num_kv_heads", "head_dim"]),
        "v": Tensor(["batch_size", "seq_len_kv", "num_kv_heads", "head_dim"]),
        **route_inputs,
        "kv_valid_bits": Tensor(
            ["batch_size", "num_kv_valid_words"],
            dtype="uint32",
            optional=True,
            description=(
                "Batch-only token validity bits: token t uses bit t % 32 of "
                "word t // 32 (LSB-first); one means valid. Padding bits "
                "beyond the K/V length are ignored; the mask applies only to "
                "exact routes."
            ),
        ),
        "q_block_size": Scalar("int32", optional=wrapper),
        "kv_block_size": Scalar("int32", optional=wrapper),
        "mask_type": Scalar("string", optional=True),
        "sm_scale": Scalar("float32", optional=True),
        "output_scale": Scalar("float32", optional=True),
    }
    if wrapper:
        inputs["validate"] = Scalar(
            "bool",
            optional=True,
            description="Whether to validate per-run tensor structure.",
        )
    constraints = [
        "num_qo_heads % num_kv_heads == 0",
        "num_qo_heads // num_kv_heads in (1, 2, 4, 8, 16, 32)",
        "head_dim == 128",
        "q_block_size > 0",
        "(q_block_size * (num_qo_heads // num_kv_heads)) % 8 == 0",
        (
            "kv_block_size in (8, 16, 32) or "
            "(kv_block_size > 0 and kv_block_size % 64 == 0)"
        ),
        "kv_valid_bits is None or num_kv_valid_words == (seq_len_kv + 31) // 32",
        *route_constraints,
    ]
    if use_block_sparse:
        tags = [
            "backend:prims-ts",
            "sparse:block",
            f"sparse-format:{sparse_format}",
            "routes:proxy" if use_proxy_routes else "routes:exact",
            "status:experimental",
        ]
        if wrapper:
            description = (
                "Reusable PrimTS block-sparse MHA/GQA/MQA attention over compact "
                f"BSHD Q/K/V and live per-KV-head {route_name} metadata. Block "
                "geometry and mask type are retained by plan() and represented "
                "as optional trace context."
            )
        else:
            description = (
                "One-shot PrimTS block-sparse MHA/GQA/MQA attention over compact "
                f"BSHD Q/K/V and per-KV-head {route_name} metadata."
            )
    else:
        # A dense run takes Q/K/V only: no route metadata or token mask.
        del axes["num_kv_valid_words"]
        del inputs["kv_valid_bits"]
        constraints.remove(
            "kv_valid_bits is None or num_kv_valid_words == (seq_len_kv + 31) // 32"
        )
        tags = [
            "backend:prims-ts",
            "sparse:none",
            "routes:dense",
            "status:experimental",
        ]
        if wrapper:
            description = (
                "Reusable PrimTS dense MHA/GQA/MQA attention over compact BSHD "
                "Q/K/V, the dense mode of the block-sparse wrapper. Block geometry "
                "and mask type are retained by plan() and represented as optional "
                "trace context."
            )
        else:
            description = (
                "One-shot PrimTS dense MHA/GQA/MQA attention over compact BSHD "
                "Q/K/V, the dense mode of the block-sparse API."
            )
    return TraceTemplate(
        op_type="block_sparse",
        name_prefix=f"prims_ts_block_sparse{'_wrapper' if wrapper else ''}{suffix}",
        description=description,
        axes=axes,
        inputs=inputs,
        outputs={
            "output": Tensor(
                ["batch_size", "seq_len_q", "num_qo_heads", "head_dim"],
                dtype_from="q",
                param="out",
            )
        },
        constraints=constraints,
        tags=tags,
    )


_PRIMS_TS_BLOCK_SPARSE_TRACES = {
    (sparse_format, use_proxy_routes): _make_prims_ts_block_sparse_trace(
        sparse_format=sparse_format,
        use_proxy_routes=use_proxy_routes,
        wrapper=False,
    )
    for sparse_format, use_proxy_routes in _BLOCK_SPARSE_ROUTE_MODES
}
prims_ts_block_sparse_trace = _PRIMS_TS_BLOCK_SPARSE_TRACES[("bsr", False)]
_PRIMS_TS_DENSE_TRACE = _make_prims_ts_block_sparse_trace(
    sparse_format="bsr", use_proxy_routes=False, wrapper=False, use_block_sparse=False
)


def prims_ts_block_sparse_trace_dispatch(**kwargs):
    """Select a contiguous one-shot schema from its explicit mode arguments."""

    v = kwargs.get("v")
    k = kwargs.get("k")
    q = kwargs.get("q")
    p_dtype = (
        v.dtype
        if isinstance(v, torch.Tensor)
        else (q.dtype if isinstance(q, torch.Tensor) else None)
    )
    kv_tensor = (
        k
        if isinstance(k, torch.Tensor) and k.ndim == 4
        else (v if isinstance(v, torch.Tensor) and v.ndim == 4 else None)
    )
    num_kv_heads = int(kv_tensor.shape[2]) if kv_tensor is not None else None
    if not kwargs.get("use_block_sparse", True):
        base = _prims_ts_block_sparse_rescale_threshold_trace(
            _PRIMS_TS_DENSE_TRACE,
            kwargs,
            p_dtype=p_dtype,
            num_kv_heads=num_kv_heads,
            use_block_sparse=False,
        )
        return _prims_ts_scale_trace(base, kwargs, names=("sm_scale", "output_scale"))
    sparse_format = kwargs.get("sparse_format", "bsr")
    use_proxy_routes = kwargs.get("use_proxy_routes", False)
    base = _prims_ts_sparse_pattern_trace(
        _PRIMS_TS_BLOCK_SPARSE_TRACES[(sparse_format, use_proxy_routes)],
        kwargs.get("share_pattern_across_kv_heads", False),
        bound=False,
    )
    base = _prims_ts_block_sparse_rescale_threshold_trace(
        base,
        kwargs,
        p_dtype=p_dtype,
        num_kv_heads=num_kv_heads,
        use_block_sparse=True,
    )
    return _prims_ts_scale_trace(base, kwargs, names=("sm_scale", "output_scale"))


prims_ts_block_sparse_trace_dispatch.templates = _prims_ts_scale_trace_templates(  # type: ignore[attr-defined]
    [
        _prims_ts_sparse_pattern_trace(template, shared, bound=False)
        for template in _PRIMS_TS_BLOCK_SPARSE_TRACES.values()
        for shared in (False, True)
    ]
    + [_PRIMS_TS_DENSE_TRACE],
    names=("sm_scale", "output_scale"),
    bound=False,
)


def _make_prims_ts_paged_block_sparse_trace(
    *, combined: bool, wrapper: bool
) -> TraceTemplate:
    route_axes, route_inputs, route_constraints, _ = _block_sparse_route_schema(
        "bsr", False, kv_len_axis="max_seq_len_kv"
    )
    cache_form = "combined" if combined else "tuple"
    axes: dict[str, Var | Const] = {
        "batch_size": Var(description="Number of requests."),
        "seq_len_q": Var(description="Fixed query length per request."),
        "max_seq_len_kv": Var(
            description="Static maximum logical K/V length planned for every request."
        ),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "num_kv_valid_words": Var(
            description="Number of optional token-validity words per batch."
        ),
    }
    if not wrapper:
        axes["q_block_size"] = Const(abbrev="qb")
        axes["kv_block_size"] = Const(abbrev="kb")
    axes.update(route_axes)
    axes["num_pages"] = Var(description="Total number of allocated physical KV pages.")
    axes["page_size"] = Const(abbrev="ps")
    if combined:
        axes["kv_planes"] = Const(
            abbrev="", description="K/V plane count; required to be 2."
        )
    axes["max_pages_per_seq"] = Var(description="Fixed page-table column capacity.")

    inputs: dict[str, Tensor | Scalar] = {
        "q": Tensor(["batch_size", "seq_len_q", "num_qo_heads", "head_dim"]),
    }
    if combined:
        inputs["paged_kv_cache"] = Tensor(
            ["num_pages", "kv_planes", "num_kv_heads", "page_size", "head_dim"],
            description="Combined K/V pages in HND layout.",
        )
    else:
        inputs["k_cache"] = Tensor(
            ["num_pages", "num_kv_heads", "page_size", "head_dim"],
            param="paged_kv_cache",
            tuple_idx=0,
            description="K pages in the separate HND paged-cache form.",
        )
        inputs["v_cache"] = Tensor(
            ["num_pages", "num_kv_heads", "page_size", "head_dim"],
            param="paged_kv_cache",
            tuple_idx=1,
            description="V pages in the separate HND paged-cache form.",
        )
    inputs["block_tables"] = Tensor(
        ["batch_size", "max_pages_per_seq"],
        dtype="int32",
        description=(
            "Physical page IDs in a fixed 2D table; rows may use a padded "
            "non-overlapping stride and entries beyond the live length are ignored."
        ),
    )
    inputs.update(
        {
            "max_seq_len_kv": Scalar(
                "int32",
                optional=wrapper,
                description="Static maximum logical K/V length used for planning.",
            ),
            "seq_lens_kv": Tensor(
                ["batch_size"],
                dtype="int32",
                description="Live per-request logical K/V lengths read for this call.",
            ),
            **route_inputs,
            "kv_valid_bits": Tensor(
                ["batch_size", "num_kv_valid_words"],
                dtype="uint32",
                optional=True,
                description=(
                    "Batch-only token validity bits: token t uses bit t % 32 of "
                    "word t // 32 (LSB-first); one means valid. Padding bits "
                    "beyond the K/V length are ignored; the mask applies only to "
                    "exact routes."
                ),
            ),
            "q_block_size": Scalar("int32", optional=wrapper),
            "kv_block_size": Scalar("int32", optional=wrapper),
            "mask_type": Scalar("string", optional=True),
            "sm_scale": Scalar("float32", optional=True),
            "output_scale": Scalar("float32", optional=True),
        }
    )
    if wrapper:
        inputs["validate"] = Scalar(
            "bool",
            optional=True,
            description="Whether to validate per-run tensor structure.",
        )

    constraints = [
        "num_qo_heads % num_kv_heads == 0",
        "num_qo_heads // num_kv_heads in (1, 2, 4, 8, 16, 32)",
        "head_dim == 128",
        "q_block_size > 0",
        "(q_block_size * (num_qo_heads // num_kv_heads)) % 8 == 0",
        (
            "kv_block_size in (8, 16, 32) or "
            "(kv_block_size > 0 and kv_block_size % 64 == 0)"
        ),
        "kv_valid_bits is None or num_kv_valid_words == (max_seq_len_kv + 31) // 32",
        *route_constraints,
    ]
    constraints.append("max_pages_per_seq * page_size >= max_seq_len_kv")
    constraints.extend(
        [
            "max_seq_len_kv >= (seq_len_q if mask_type == 'causal' else 1)",
            "min(seq_lens_kv) >= (seq_len_q if mask_type == 'causal' else 1)",
            "max(seq_lens_kv) <= max_seq_len_kv",
            "page_size in (16, 32, 64, 128)",
            "page_size >= (kv_block_size if kv_block_size < 64 else 64)",
            "page_size % (kv_block_size if kv_block_size < 64 else 64) == 0",
        ]
    )
    if combined:
        constraints.append("kv_planes == 2")

    if wrapper:
        description = (
            "Reusable PrimTS block-sparse MHA/GQA/MQA attention over compact "
            f"fixed-length BSHD Q, the {cache_form} HND paged KV cache form, "
            "and live page tables, K/V lengths, and per-KV-head BSR metadata. "
            "Static K/V capacity, block geometry, and mask type are retained "
            "by plan() and represented as optional trace context."
        )
    else:
        description = (
            "One-shot PrimTS block-sparse MHA/GQA/MQA attention over compact "
            f"fixed-length BSHD Q, the {cache_form} HND paged KV cache form, "
            "and live request page tables, K/V lengths, and per-KV-head BSR "
            "metadata."
        )
    return TraceTemplate(
        op_type="block_sparse",
        name_prefix=(
            f"prims_ts_paged_block_sparse{'_wrapper' if wrapper else ''}_{cache_form}"
        ),
        description=description,
        axes=axes,
        inputs=inputs,
        outputs={
            "output": Tensor(
                ["batch_size", "seq_len_q", "num_qo_heads", "head_dim"],
                dtype_from="q",
                param="out",
            )
        },
        constraints=constraints,
        tags=[
            "backend:prims-ts",
            "sparse:block",
            "sparse-format:bsr",
            "routes:exact",
            "status:experimental",
            "kv-cache:paged",
        ],
    )


_PRIMS_TS_PAGED_BLOCK_SPARSE_TRACES = {
    combined: _make_prims_ts_paged_block_sparse_trace(combined=combined, wrapper=False)
    for combined in (False, True)
}


def prims_ts_paged_block_sparse_trace_dispatch(**kwargs):
    """Select the tuple or combined paged-KV block-sparse schema."""

    cache = kwargs.get("paged_kv_cache")
    combined = isinstance(cache, torch.Tensor)
    q = kwargs.get("q")
    if combined:
        p_dtype = cache.dtype
        num_kv_heads = int(cache.shape[2]) if cache.ndim == 5 else None
    elif (
        isinstance(cache, (tuple, list))
        and len(cache) == 2
        and isinstance(cache[1], torch.Tensor)
    ):
        p_dtype = cache[1].dtype
        num_kv_heads = int(cache[1].shape[1]) if cache[1].ndim == 4 else None
    else:
        p_dtype = q.dtype if isinstance(q, torch.Tensor) else None
        num_kv_heads = None
    base = _prims_ts_sparse_pattern_trace(
        _PRIMS_TS_PAGED_BLOCK_SPARSE_TRACES[combined],
        kwargs.get("share_pattern_across_kv_heads", False),
        bound=False,
    )
    base = _prims_ts_block_sparse_rescale_threshold_trace(
        base,
        kwargs,
        p_dtype=p_dtype,
        num_kv_heads=num_kv_heads,
        use_block_sparse=True,
    )
    return _prims_ts_scale_trace(base, kwargs, names=("sm_scale", "output_scale"))


prims_ts_paged_block_sparse_trace_dispatch.templates = _prims_ts_scale_trace_templates(  # type: ignore[attr-defined]
    [
        _prims_ts_sparse_pattern_trace(template, shared, bound=False)
        for template in _PRIMS_TS_PAGED_BLOCK_SPARSE_TRACES.values()
        for shared in (False, True)
    ],
    names=("sm_scale", "output_scale"),
    bound=False,
)


_PRIMS_TS_BLOCK_SPARSE_WRAPPER_TRACES = {
    (sparse_format, use_proxy_routes): _make_prims_ts_block_sparse_trace(
        sparse_format=sparse_format,
        use_proxy_routes=use_proxy_routes,
        wrapper=True,
    )
    for sparse_format, use_proxy_routes in _BLOCK_SPARSE_ROUTE_MODES
}
_PRIMS_TS_DENSE_WRAPPER_TRACE = _make_prims_ts_block_sparse_trace(
    sparse_format="bsr", use_proxy_routes=False, wrapper=True, use_block_sparse=False
)


def _require_prims_ts_block_sparse_wrapper_state(
    kwargs: dict[str, object], wrapper_name: str
) -> object:
    """Require bound-method tracing after the reusable wrapper is planned."""

    wrapper = kwargs.get("self")
    if wrapper is None:
        raise ValueError(
            f"Tracing {wrapper_name}.run requires the live wrapper's plan state. "
            "Use flashinfer.fi_trace(wrapper.run, ...) instead of "
            "wrapper.run.fi_trace(...)."
        )
    state = getattr(wrapper, "plan_state", None)
    if state is None:
        raise RuntimeError("plan() must be called before run()")
    return state


def prims_ts_block_sparse_wrapper_trace_dispatch(**kwargs):
    """Trace a planned contiguous block-sparse wrapper run."""

    state = _require_prims_ts_block_sparse_wrapper_state(kwargs, "BlockSparseTSWrapper")
    v = kwargs.get("v")
    q = kwargs.get("q")
    p_dtype = (
        v.dtype
        if isinstance(v, torch.Tensor)
        else (q.dtype if isinstance(q, torch.Tensor) else None)
    )
    if not getattr(state, "use_block_sparse", True):
        base = _prims_ts_rescale_threshold_trace(
            _PRIMS_TS_DENSE_WRAPPER_TRACE, kwargs, state=state, p_dtype=p_dtype
        )
        return _prims_ts_scale_trace(
            base,
            kwargs,
            names=("sm_scale", "output_scale"),
            bound=True,
        )
    route_mode = (
        state.sparse_format,  # type: ignore[attr-defined]
        state.use_proxy_routes,  # type: ignore[attr-defined]
    )
    base = _prims_ts_sparse_pattern_trace(
        _PRIMS_TS_BLOCK_SPARSE_WRAPPER_TRACES[route_mode],
        getattr(state, "share_pattern_across_kv_heads", False),
        bound=True,
    )
    base = _prims_ts_rescale_threshold_trace(base, kwargs, state=state, p_dtype=p_dtype)
    return _prims_ts_scale_trace(
        base, kwargs, names=("sm_scale", "output_scale"), bound=True
    )


prims_ts_block_sparse_wrapper_trace_dispatch.templates = (  # type: ignore[attr-defined]
    _prims_ts_scale_trace_templates(
        [
            _prims_ts_sparse_pattern_trace(template, shared, bound=True)
            for template in _PRIMS_TS_BLOCK_SPARSE_WRAPPER_TRACES.values()
            for shared in (False, True)
        ]
        + [_PRIMS_TS_DENSE_WRAPPER_TRACE],
        names=("sm_scale", "output_scale"),
        bound=True,
    )
)


_PRIMS_TS_PAGED_BLOCK_SPARSE_WRAPPER_TRACES = {
    combined: _make_prims_ts_paged_block_sparse_trace(combined=combined, wrapper=True)
    for combined in (False, True)
}


def prims_ts_paged_block_sparse_wrapper_trace_dispatch(**kwargs):
    """Trace a planned paged block-sparse wrapper for either cache form."""

    state = _require_prims_ts_block_sparse_wrapper_state(
        kwargs, "BlockSparsePagedTSWrapper"
    )
    cache = kwargs.get("paged_kv_cache")
    combined = isinstance(cache, torch.Tensor)
    q = kwargs.get("q")
    if combined:
        p_dtype = cache.dtype
    elif (
        isinstance(cache, (tuple, list))
        and len(cache) == 2
        and isinstance(cache[1], torch.Tensor)
    ):
        p_dtype = cache[1].dtype
    else:
        p_dtype = q.dtype if isinstance(q, torch.Tensor) else None
    base = _prims_ts_sparse_pattern_trace(
        _PRIMS_TS_PAGED_BLOCK_SPARSE_WRAPPER_TRACES[combined],
        getattr(state, "share_pattern_across_kv_heads", False),
        bound=True,
    )
    base = _prims_ts_rescale_threshold_trace(base, kwargs, state=state, p_dtype=p_dtype)
    return _prims_ts_scale_trace(
        base, kwargs, names=("sm_scale", "output_scale"), bound=True
    )


prims_ts_paged_block_sparse_wrapper_trace_dispatch.templates = (  # type: ignore[attr-defined]
    _prims_ts_scale_trace_templates(
        [
            _prims_ts_sparse_pattern_trace(template, shared, bound=True)
            for template in _PRIMS_TS_PAGED_BLOCK_SPARSE_WRAPPER_TRACES.values()
            for shared in (False, True)
        ],
        names=("sm_scale", "output_scale"),
        bound=True,
    )
)


# PrimTS decode schemas. Query storage is part of the public ABI, so fixed SQ1,
# fixed multi-Q, and packed Q use distinct templates. In particular, a rank-3
# query is not sufficient to identify packed mode: ``qo_indptr is not None`` is
# the semantic discriminator.

_Q_FIXED_ONE = "fixed_one"
_Q_FIXED_MULTI = "fixed_multi"
_Q_PACKED = "packed"


def _fmha_q_schema(q_mode: str):
    if q_mode == _Q_PACKED:
        return (
            {
                "batch_size": Var(description="Number of decode requests."),
                "total_q": Var(description="Total packed query-token count."),
            },
            ["total_q", "num_qo_heads", "head_dim"],
            ["total_q", "num_qo_heads", "head_dim"],
            "_packed_q",
        )
    if q_mode == _Q_FIXED_MULTI:
        return (
            {
                "batch_size": Var(description="Number of decode requests."),
                "seq_len_q": Const(
                    abbrev="sq", description="Fixed query length per request."
                ),
            },
            ["batch_size", "seq_len_q", "num_qo_heads", "head_dim"],
            ["batch_size", "seq_len_q", "num_qo_heads", "head_dim"],
            "_multi_q",
        )
    return (
        {"batch_size": Var(description="Number of decode requests.")},
        ["batch_size", "num_qo_heads", "head_dim"],
        ["batch_size", "num_qo_heads", "head_dim"],
        "",
    )


class _FmhaDecodeTraceTemplatePatch(TraceTemplate):
    """Preserve unpacked decode names while distinguishing packed NVFP4."""

    def definition_name(self, axis_values: dict[str, int]) -> str:
        name = super().definition_name(axis_values)
        head_dim = axis_values.get("head_dim")
        storage_head_dim = axis_values.get("kv_storage_head_dim")
        if (
            head_dim is not None
            and storage_head_dim is not None
            and storage_head_dim * 2 == head_dim
        ):
            return f"{name}_nvfp4"
        return name


def _add_fmha_cache_schema(
    inputs, axes, *, cache_param: str, combined: bool, encoded_page_size: int = 0
):
    axes["kv_storage_head_dim"] = Const(
        abbrev="", description="Stored K/V width; D/2 for packed NVFP4."
    )
    axes["kv_scale_groups"] = Var(
        description="NVFP4 scale groups; one per 16 logical values."
    )
    storage_axis = "storage_page_size" if encoded_page_size else "page_size"
    if encoded_page_size:
        axes["storage_page_size"] = axes["page_size"]
        axes["page_size"] = Const(
            abbrev="sps",
            value=encoded_page_size,
            description="Semantic size addressed by encoded subpage locators.",
        )
    if combined:
        axes["kv_planes"] = Const(
            abbrev="", description="K/V plane count; required to be 2."
        )
        inputs[cache_param] = Tensor(
            [
                "num_pages",
                "kv_planes",
                "num_kv_heads",
                storage_axis,
                "kv_storage_head_dim",
            ]
        )
        return
    inputs["k_cache"] = Tensor(
        ["num_pages", "num_kv_heads", storage_axis, "kv_storage_head_dim"],
        param=cache_param,
        tuple_idx=0,
    )
    inputs["v_cache"] = Tensor(
        ["num_pages", "num_kv_heads", storage_axis, "kv_storage_head_dim"],
        param=cache_param,
        tuple_idx=1,
    )


def _fmha_cache_storage_page_size(cache) -> int | None:
    """Return the physical token extent of an HND paged-KV cache."""

    if isinstance(cache, torch.Tensor):
        return int(cache.shape[-2]) if cache.ndim >= 2 else None
    if isinstance(cache, (tuple, list)) and cache:
        first_cache = cache[0]
        if isinstance(first_cache, torch.Tensor) and first_cache.ndim >= 2:
            return int(first_cache.shape[-2])
    return None


def _fmha_encoded_page_size(kwargs, *, cache_param: str) -> int:
    """Return the encoded semantic fragment size, or zero for native pages."""

    semantic_page_size = kwargs.get("page_size")
    if semantic_page_size is None:
        return 0
    if isinstance(semantic_page_size, bool) or not isinstance(semantic_page_size, int):
        raise TypeError("page_size must be an integer when tracing PrimTS decode")
    storage_page_size = _fmha_cache_storage_page_size(kwargs.get(cache_param))
    if storage_page_size is None:
        raise ValueError(
            "Tracing an explicit PrimTS page_size requires a paged KV cache "
            "whose physical storage extent can be inspected."
        )
    if semantic_page_size == storage_page_size:
        return 0
    if semantic_page_size not in (4, 8, 16, 32, 64, 128):
        raise ValueError(
            "A PrimTS page_size that differs from the physical cache extent "
            "must be one of (4, 8, 16, 32, 64, 128) (encoded subpage locators)."
        )
    if (
        storage_page_size <= semantic_page_size
        or storage_page_size % semantic_page_size
    ):
        raise ValueError(
            "Encoded PrimTS cache storage must be larger than and divisible "
            "by the semantic page size."
        )
    return semantic_page_size


def _reject_prims_ts_quant_output_trace(kwargs, plan_state=None) -> None:
    """Refuse PrimTS decode calls with a quantized (block-scaled) output.

    The decode schemas describe one 16-bit or E4M3 output. A quantized call
    writes E4M3 data plus an ``out_scale`` tensor, and its data dtype may be
    inferred from ``out_scale`` alone, so it would be traced as a plain
    output without its scales. Reject it until the schemas describe the
    scale output; the call itself still runs when auto-dump catches this.
    """
    if (
        kwargs.get("out_scale") is not None
        or getattr(plan_state, "out_scale_dtype", None) is not None
    ):
        raise NotImplementedError(
            "fi_trace does not describe PrimTS quantized decode outputs "
            "(out_scale / out_scale_dtype) yet"
        )


def _fmha_trace_variant(kwargs, *, query_param: str, cache_param: str, plan_state=None):
    query = kwargs.get(query_param)
    if kwargs.get("qo_indptr") is not None:
        q_mode = _Q_PACKED
    elif isinstance(query, torch.Tensor) and query.ndim == 4:
        q_mode = _Q_FIXED_MULTI
    else:
        q_mode = _Q_FIXED_ONE

    out = kwargs.get("out")
    requested_out_dtype = kwargs.get("out_dtype")
    if plan_state is None:
        plan_state = getattr(kwargs.get("self"), "plan_state", None)
    if isinstance(out, torch.Tensor):
        out_dtype = out.dtype
    elif isinstance(requested_out_dtype, torch.dtype):
        out_dtype = requested_out_dtype
    elif isinstance(getattr(plan_state, "out_dtype", None), torch.dtype):
        # Reusable wrappers retain the planned output dtype.  In particular,
        # an FP8-input plan may allocate FP16/BF16 output even though run() has no
        # out_dtype argument and the caller omits an explicit out buffer.
        out_dtype = plan_state.out_dtype
    elif isinstance(query, torch.Tensor):
        out_dtype = query.dtype
    else:
        out_dtype = None
    out_dtype = (
        str(out_dtype).removeprefix("torch.")
        if isinstance(query, torch.Tensor)
        and query.dtype == torch.float8_e4m3fn
        and out_dtype in (torch.float16, torch.bfloat16)
        else None
    )
    return isinstance(kwargs.get(cache_param), torch.Tensor), out_dtype, q_mode


@lru_cache(maxsize=None)
def _make_attention_ts_decode_trace(
    *,
    combined: bool,
    out_dtype: str | None,
    q_mode: str,
    encoded_page_size: int = 0,
):
    cache_form = "combined" if combined else "tuple"
    storage_axis = "storage_page_size" if encoded_page_size else "page_size"
    page_suffix = f"_encoded_page{encoded_page_size}" if encoded_page_size else ""
    output_suffix = {None: "", "float16": "_fp16_output", "bfloat16": "_bf16_output"}[
        out_dtype
    ]
    q_axes, q_shape, output_shape, q_suffix = _fmha_q_schema(q_mode)
    axes: dict[str, Var | Const] = {
        **q_axes,
        "workspace_size": Var(description="Optional caller scratch size in bytes."),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "num_pages": Var(description="Physical KV-cache page capacity."),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(
            description="Physical page-table capacity per request."
        ),
        "len_qo_indptr": Var(description="Length of cumulative Q offsets."),
    }
    inputs: dict[str, Tensor | Scalar] = {"q": Tensor(q_shape)}
    _add_fmha_cache_schema(
        inputs,
        axes,
        cache_param="paged_kv_cache",
        combined=combined,
        encoded_page_size=encoded_page_size,
    )
    inputs.update(
        {
            "block_tables": Tensor(["batch_size", "max_pages_per_seq"], dtype="int32"),
            "seq_lens_kv": Tensor(["batch_size"], dtype="int32"),
            "workspace_buffer": Tensor(
                ["workspace_size"], dtype="uint8", optional=True
            ),
            "max_kv_len": Scalar("int32", optional=True),
            "validate": Scalar("bool", optional=True),
            "qo_indptr": Tensor(
                ["len_qo_indptr"], dtype="int32", optional=q_mode != _Q_PACKED
            ),
            "k_sf_cache": Tensor(
                ["num_pages", "num_kv_heads", storage_axis, "kv_scale_groups"],
                dtype="float8_e4m3fn",
                param="kv_scale_factors",
                tuple_idx=0,
                optional=True,
            ),
            "v_sf_cache": Tensor(
                ["num_pages", "num_kv_heads", storage_axis, "kv_scale_groups"],
                dtype="float8_e4m3fn",
                param="kv_scale_factors",
                tuple_idx=1,
                optional=True,
            ),
            "seq_len_q": Scalar("int32", optional=True),
            "max_q_len": Scalar("int32", optional=True),
            "mask_type": Scalar("string", optional=True),
            "window_left": Scalar("int32", optional=True),
            "kv_layout": Scalar("string", optional=True),
            "softmax_scale": Scalar("float32", optional=True),
            "output_scale": Scalar("float32", optional=True),
            "out_dtype": Scalar("dtype", optional=True),
            "split_kv": Scalar("bool", optional=True),
        }
    )
    if encoded_page_size:
        inputs["semantic_page_size"] = Scalar(
            "int32",
            param="page_size",
            description="Semantic fragment size addressed by encoded locators.",
        )
    constraints = [
        "head_dim in (64, 128, 256, 512)",
        "head_dim != 512 or (q.dtype == 'float8_e4m3fn' and "
        "kv_storage_head_dim == head_dim // 2 and k_sf_cache is not None "
        "and v_sf_cache is not None)",
        "page_size in (4, 8, 16, 32, 64, 128)",
        "kv_storage_head_dim in (head_dim, head_dim // 2)",
        "k_sf_cache is None or kv_scale_groups * 16 == head_dim",
        *(
            ["storage_page_size > page_size", "storage_page_size % page_size == 0"]
            if encoded_page_size
            else []
        ),
        "max_pages_per_seq * page_size >= max(seq_lens_kv)",
        "min(seq_lens_kv) >= 1",
        "num_qo_heads % num_kv_heads == 0",
        "1 <= num_qo_heads // num_kv_heads <= 128",
        "window_left == -1 or mask_type == 'causal'",
        "kv_layout == 'HND'",
    ]
    if combined:
        constraints.append("kv_planes == 2")
    if q_mode == _Q_PACKED:
        constraints.extend(
            [
                "len_qo_indptr == batch_size + 1",
                "total_q == qo_indptr[-1].item()",
                "max(qo_indptr[1:] - qo_indptr[:-1]) <= max_q_len",
            ]
        )
    elif q_mode == _Q_FIXED_MULTI:
        constraints.append("seq_len_q >= 2")
    else:
        constraints.append("seq_len_q == 1")
    template = _FmhaDecodeTraceTemplatePatch(
        op_type="gqa_paged",
        name_prefix=f"attention_ts_decode_{cache_form}{page_suffix}{output_suffix}{q_suffix}",
        description=(
            "One-shot PrimTS GQA decode over a fixed row-strided page table "
            f"using the {cache_form} HND cache form. Fixed multi-Q "
            "uses [B,SQ,Hq,D]; packed Q uses [total_q,Hq,D] with cumulative "
            "qo_indptr offsets."
        ),
        axes=axes,
        inputs=inputs,
        outputs={
            "output": Tensor(
                output_shape,
                dtype=out_dtype,
                dtype_from=None if out_dtype else "q",
                param="out",
            )
        },
        constraints=constraints,
        tags=["stage:decode", "backend:prims-ts", "status:experimental"],
    )
    return template


# Representative native/encoded layouts suffice for discovery. Other supported
# fragment sizes are built lazily by the cached factories during dispatch.
_ATTENTION_TS_DECODE_TRACES = {
    (
        combined,
        out_dtype,
        q_mode,
        encoded_page_size,
    ): _make_attention_ts_decode_trace(
        combined=combined,
        out_dtype=out_dtype,
        q_mode=q_mode,
        encoded_page_size=encoded_page_size,
    )
    for combined in (False, True)
    for out_dtype in (None, "float16", "bfloat16")
    for q_mode in (_Q_FIXED_ONE, _Q_FIXED_MULTI, _Q_PACKED)
    for encoded_page_size in (0, 4)
}


def attention_ts_decode_trace_dispatch(**kwargs):
    """Select one-shot FMHA storage, cache, and output-dtype schema."""

    _reject_prims_ts_quant_output_trace(kwargs)
    combined, out_dtype, q_mode = _fmha_trace_variant(
        kwargs, query_param="q", cache_param="paged_kv_cache"
    )
    base = _make_attention_ts_decode_trace(
        combined=combined,
        out_dtype=out_dtype,
        q_mode=q_mode,
        encoded_page_size=_fmha_encoded_page_size(kwargs, cache_param="paged_kv_cache"),
    )
    base = _prims_ts_rescale_threshold_trace(
        base, kwargs, p_dtype=_prims_ts_decode_p_dtype(kwargs)
    )
    return _prims_ts_scale_trace(base, kwargs)


attention_ts_decode_trace_dispatch.templates = _prims_ts_scale_trace_templates(  # type: ignore[attr-defined]
    _ATTENTION_TS_DECODE_TRACES.values(), bound=False
)


def _make_prims_ts_decode_wrapper_trace(
    *,
    combined: bool,
    out_dtype: str | None,
    q_mode: str,
    mask_type: str,
    window_left: int,
    max_q_len: int,
    max_kv_len: int,
    kv_prefix_mode: str,
    kv_lengths_mode: str,
    plan_owns_seq_lens: bool,
    encoded_page_size: int = 0,
    split_kv: bool = True,
):
    """Describe one plan-bound ``BatchDecodePagedTSWrapper.run`` call."""

    cache_form = "combined" if combined else "tuple"
    storage_axis = "storage_page_size" if encoded_page_size else "page_size"
    page_suffix = f"_encoded_page{encoded_page_size}" if encoded_page_size else ""
    output_suffix = {None: "", "float16": "_fp16_output", "bfloat16": "_bf16_output"}[
        out_dtype
    ]
    q_axes, q_shape, output_shape, q_suffix = _fmha_q_schema(q_mode)
    axes: dict[str, Var | Const] = {
        **q_axes,
        "split_kv_allowed": Const(abbrev="", value=int(split_kv)),
        "max_q_len": Const(
            abbrev="maxq",
            value=max_q_len,
            description="Query-length capacity frozen by plan().",
        ),
        "max_kv_len": Const(
            abbrev="maxk",
            value=max_kv_len,
            description="K/V-length capacity frozen by plan().",
        ),
        "causal": Const(
            abbrev="",
            value=int(mask_type == "causal"),
            description="One for a causal plan and zero for a dense plan.",
        ),
        "window_left": Const(
            abbrev="wl",
            value=window_left,
            description="Sliding-window extent frozen by plan().",
        ),
        "planned_full_kv_prefix": Const(
            abbrev="pf",
            value=int(kv_prefix_mode == "planned_full"),
            description="Whether plan() compiled the full-prefix specialization.",
        ),
        "planned_uniform_max_kv_lengths": Const(
            abbrev="um",
            value=int(kv_lengths_mode == "planned_uniform_max"),
            description="Whether plan() compiled uniform maximum K/V lengths.",
        ),
        "plan_owns_seq_lens": Const(
            abbrev="",
            value=int(plan_owns_seq_lens),
            description=(
                "One when plan() owns the K/V length vector and zero when "
                "run() supplies it."
            ),
        ),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "num_pages": Var(description="Physical KV-cache page capacity."),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(
            description="Physical page-table capacity per request."
        ),
        "len_qo_indptr": Var(description="Length of cumulative Q offsets."),
    }
    inputs: dict[str, Tensor | Scalar] = {"q": Tensor(q_shape)}
    _add_fmha_cache_schema(
        inputs,
        axes,
        cache_param="paged_kv_cache",
        combined=combined,
        encoded_page_size=encoded_page_size,
    )
    inputs.update(
        {
            "block_tables": Tensor(
                ["batch_size", "max_pages_per_seq"],
                dtype="int32",
                description=(
                    "Required fixed row-strided physical page table supplied to run()."
                ),
            ),
            "seq_lens_kv": Tensor(
                ["batch_size"],
                dtype="int32",
                optional=plan_owns_seq_lens,
                description=(
                    "Plan-owned per-request K/V lengths; this is optional trace "
                    "context and run() must receive seq_lens_kv=None."
                    if plan_owns_seq_lens
                    else "Required per-request K/V lengths supplied to run()."
                ),
            ),
            "qo_indptr": Tensor(
                ["len_qo_indptr"],
                dtype="int32",
                optional=q_mode != _Q_PACKED,
                description="Cumulative Q offsets required by a packed-Q run.",
            ),
            "k_sf_cache": Tensor(
                ["num_pages", "num_kv_heads", storage_axis, "kv_scale_groups"],
                dtype="float8_e4m3fn",
                param="kv_scale_factors",
                tuple_idx=0,
                optional=True,
            ),
            "v_sf_cache": Tensor(
                ["num_pages", "num_kv_heads", storage_axis, "kv_scale_groups"],
                dtype="float8_e4m3fn",
                param="kv_scale_factors",
                tuple_idx=1,
                optional=True,
            ),
            "softmax_scale": Scalar("float32", optional=True),
            "output_scale": Scalar("float32", optional=True),
            "validate": Scalar(
                "bool",
                optional=True,
                description="Whether to validate per-run tensors and metadata values.",
            ),
        }
    )
    constraints = [
        "head_dim in (64, 128, 256, 512)",
        "head_dim != 512 or (q.dtype == 'float8_e4m3fn' and "
        "kv_storage_head_dim == head_dim // 2 and k_sf_cache is not None "
        "and v_sf_cache is not None)",
        "page_size in (4, 8, 16, 32, 64, 128)",
        "kv_storage_head_dim in (head_dim, head_dim // 2)",
        "k_sf_cache is None or kv_scale_groups * 16 == head_dim",
        *(
            ["storage_page_size > page_size", "storage_page_size % page_size == 0"]
            if encoded_page_size
            else []
        ),
        "num_qo_heads % num_kv_heads == 0",
        "1 <= num_qo_heads // num_kv_heads <= 128",
        "max_pages_per_seq * page_size >= max(seq_lens_kv)",
        "min(seq_lens_kv) >= 1",
        "max(seq_lens_kv) <= max_kv_len",
        *(
            [
                "len_qo_indptr == batch_size + 1",
                "total_q == qo_indptr[-1].item()",
                "max(qo_indptr[1:] - qo_indptr[:-1]) <= max_q_len",
            ]
            if q_mode == _Q_PACKED
            else []
        ),
    ]
    if combined:
        constraints.append("kv_planes == 2")
    if q_mode == _Q_FIXED_MULTI:
        constraints.append("seq_len_q >= 2")
    template = _FmhaDecodeTraceTemplatePatch(
        op_type="gqa_paged",
        name_prefix=(
            f"prims_ts_decode_wrapper_{cache_form}{page_suffix}{output_suffix}{q_suffix}_{mask_type}"
            f"{'_plan_seq_lens' if plan_owns_seq_lens else ''}"
            f"{'_no_split' if not split_kv else ''}"
        ),
        description=(
            "Reusable PrimTS GQA decode wrapper. The plan fixes mask, window, "
            "static bounds, and exact batch size. "
            + (
                "The plan also owns the K/V length vector, so run() must omit "
                "seq_lens_kv. Every run supplies a fixed row-strided page table; "
                "packed-Q runs also supply Q offsets."
                if plan_owns_seq_lens
                else "Every run supplies a fixed row-strided page table and K/V "
                "lengths; packed-Q runs also supply Q offsets."
            )
        ),
        axes=axes,
        inputs=inputs,
        outputs={
            "output": Tensor(
                output_shape,
                dtype=out_dtype,
                dtype_from=None if out_dtype else "q",
                param="out",
            )
        },
        constraints=constraints,
        tags=[
            "stage:decode",
            "backend:prims-ts",
            "status:experimental",
            f"mask:{mask_type}",
            f"kv-prefix-mode:{kv_prefix_mode}",
            f"kv-lengths-mode:{kv_lengths_mode}",
            f"seq-lens-source:{'plan' if plan_owns_seq_lens else 'run'}",
        ],
    )
    return template


# Finite examples support trace discovery and schema-consistency tests. Bound
# dispatch below synthesizes the exact template from the wrapper's plan state.
_PRIMS_TS_DECODE_WRAPPER_TRACE_EXAMPLES = {
    (
        combined,
        out_dtype,
        q_mode,
        plan_owns_seq_lens,
        encoded_page_size,
    ): _make_prims_ts_decode_wrapper_trace(
        combined=combined,
        out_dtype=out_dtype,
        q_mode=q_mode,
        mask_type="dense",
        window_left=-1,
        max_q_len=2 if q_mode == _Q_FIXED_MULTI else 1,
        max_kv_len=1,
        kv_prefix_mode="dynamic",
        kv_lengths_mode="dynamic",
        plan_owns_seq_lens=plan_owns_seq_lens,
        encoded_page_size=encoded_page_size,
    )
    for combined in (False, True)
    for out_dtype in (None, "float16", "bfloat16")
    for q_mode in (_Q_FIXED_ONE, _Q_FIXED_MULTI, _Q_PACKED)
    for encoded_page_size in (0, 4)
    for plan_owns_seq_lens in (False, True)
}


# Keep one stable object per plan identity: the decorator's downstream fi-trace
# cache is keyed by template id and retains its builder for the process lifetime.
@lru_cache(maxsize=None)
def _get_prims_ts_decode_wrapper_trace(
    *,
    combined: bool,
    out_dtype: str | None,
    q_mode: str,
    mask_type: str,
    window_left: int,
    max_q_len: int,
    max_kv_len: int,
    kv_prefix_mode: str,
    kv_lengths_mode: str,
    plan_owns_seq_lens: bool,
    encoded_page_size: int = 0,
    split_kv: bool = True,
) -> TraceTemplate:
    """Return one stable trace template for a frozen FMHA plan identity."""

    return _make_prims_ts_decode_wrapper_trace(
        combined=combined,
        out_dtype=out_dtype,
        q_mode=q_mode,
        mask_type=mask_type,
        window_left=window_left,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        kv_prefix_mode=kv_prefix_mode,
        kv_lengths_mode=kv_lengths_mode,
        plan_owns_seq_lens=plan_owns_seq_lens,
        encoded_page_size=encoded_page_size,
        split_kv=split_kv,
    )


def _require_bound_trace_tensors(
    kwargs: dict[str, object], *, wrapper_name: str, names: tuple[str, ...]
) -> None:
    """Reject incomplete bound traces before they emit unknown input dtypes."""

    missing = [name for name in names if not isinstance(kwargs.get(name), torch.Tensor)]
    if missing:
        raise ValueError(
            f"Tracing {wrapper_name}.run requires per-run tensor argument(s): "
            f"{', '.join(missing)}"
        )


@lru_cache(maxsize=None)
def _mixed_context_trace(storage, recipe, out_dtype, mask, window_left, sinks, lse):
    paged = storage in ("HND", "NHD")
    packed = storage != "fixed"
    q_rows = ["total_q"] if packed else ["batch_size", "seq_len_q"]
    q_shape = [*q_rows, "num_qo_heads", "head_dim"]
    axes = {
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "window_left": Const(abbrev="wl", value=window_left),
        **{axis: Var() for axis in q_rows},
    }
    inputs = {"q": Tensor(q_shape)}
    constraints = ["num_qo_heads % num_kv_heads == 0", "head_dim in (128, 256)"]
    if packed:
        axes["len_indptr"] = Var()
        inputs["qo_indptr"] = Tensor(["len_indptr"], dtype="int32")
    if paged:
        axes.update(
            num_pages=Var(),
            page_size=Const(abbrev="ps"),
            batch_size=Var(),
            max_pages_per_seq=Var(),
        )
        page_axes = ["num_kv_heads", "page_size"]
        if storage == "NHD":
            page_axes.reverse()
        kv_rows = ["num_pages", *page_axes]
        inputs["block_tables"] = Tensor(
            ["batch_size", "max_pages_per_seq"], dtype="int32"
        )
        inputs["seq_lens_kv"] = Tensor(["batch_size"], dtype="int32")
        constraints.append("len_indptr == batch_size + 1")
    elif packed:
        axes["total_kv"] = Var()
        kv_rows = ["total_kv", "num_kv_heads"]
        inputs["kv_indptr"] = Tensor(["len_indptr"], dtype="int32")
    else:
        axes["seq_len_kv"] = Var()
        kv_rows = ["batch_size", "seq_len_kv", "num_kv_heads"]

    kv_width = "head_dim"
    if recipe == "fp8_q_nvfp4_kv":
        kv_width = "packed_head_dim"
        axes[kv_width] = Const(abbrev="")
        axes["scale_groups"] = Const(abbrev="")
        constraints.extend(
            ["packed_head_dim * 2 == head_dim", "scale_groups * 16 == head_dim"]
        )
        for idx, (key, order) in enumerate(
            (("k_sf_cache", "linear"), ("v_sf_cache", "four-token interleaved"))
        ):
            inputs[key] = Tensor(
                [*kv_rows, "scale_groups"],
                param="kv_scale_factors",
                tuple_idx=idx,
                dtype="float8_e4m3fn",
                description=f"E4M3 block scales in {order} order.",
            )
    for key in ("k_cache", "v_cache") if paged else ("k", "v"):
        inputs[key] = Tensor([*kv_rows, kv_width])
    if sinks:
        inputs["attention_sinks"] = Tensor(["num_qo_heads"], dtype="float32")
    for key in ("softmax_scale", "output_scale"):
        inputs[key] = Scalar("float32", optional=True)
    outputs = {"output": Tensor(q_shape, param="out", dtype=out_dtype)}
    if lse:
        inputs["return_lse"] = Scalar("bool", optional=True)
        outputs["lse"] = Tensor(
            q_shape[:-1],
            param="lse",
            dtype="float32",
            description="Base-2 log-sum-exp.",
        )
    return TraceTemplate(
        op_type="gqa_paged" if paged else "gqa_ragged" if packed else "gqa",
        name_prefix=f"prims_ts_context_{storage.lower()}_{recipe}_{out_dtype}_{mask}"
        + ("_sinks" if sinks else "")
        + ("_lse" if lse else ""),
        description=f"PrimTS mixed-precision {mask} context attention with {storage} KV storage.",
        axes=axes,
        inputs=inputs,
        outputs=outputs,
        constraints=constraints,
        tags=[
            "stage:prefill",
            "backend:prims-ts",
            "status:experimental",
            f"mask:{mask}",
        ],
    )


def _mixed_context_dispatch(kwargs, *, paged):
    wrapper = kwargs.get("self")
    if wrapper is None:
        raise ValueError(
            "Tracing context requires the bound method: use fi_trace(wrapper.run, ...)"
        )
    state = wrapper.plan_state
    if state is None:
        raise RuntimeError("plan() must be called before run()")
    geometry = state.geometry
    threshold = _prims_ts_trace_rescale_threshold(
        kwargs,
        state=state,
        p_dtype=getattr(geometry, "pv_dtype", None),
    )
    if getattr(geometry, "vc", None) is not None and threshold > 0.0:
        raise ValueError(
            "VC-Attention context plans do not support a positive "
            "softmax_rescale_threshold_log2"
        )
    if geometry.is_fp8_q_nvfp4_kv:
        recipe = "fp8_q_nvfp4_kv"
        scales = kwargs.get("kv_scale_factors")
        if not (
            isinstance(scales, tuple)
            and len(scales) == 2
            and all(isinstance(sf, torch.Tensor) and sf.ndim == 4 for sf in scales)
        ):
            raise ValueError("NVFP4 requires two rank-four scale tensors")
    elif geometry.is_bf16_q_fp8_kv:
        recipe = "bf16_q_fp8_kv"
    else:
        return None
    storage = (
        wrapper.kv_layout if paged else "packed" if geometry.packed_query else "fixed"
    )
    base = _mixed_context_trace(
        storage,
        recipe,
        str(geometry.out_dtype).removeprefix("torch."),
        geometry.mask_type,
        geometry.window_left,
        state.use_attention_sinks,
        state.lse_mode == "base2",
    )
    _require_bound_trace_tensors(
        kwargs,
        wrapper_name=type(wrapper).__name__,
        names=tuple(
            name
            for name, desc in base.inputs.items()
            if isinstance(desc, Tensor) and desc.tuple_idx is None
        ),
    )
    base = _prims_ts_rescale_threshold_trace_variant(base, threshold)
    return _prims_ts_scale_trace(base, kwargs, bound=True)


def prims_ts_context_wrapper_trace_dispatch(**kwargs):
    return _mixed_context_dispatch(kwargs, paged=False)


def prims_ts_paged_context_wrapper_trace_dispatch(**kwargs):
    return _mixed_context_dispatch(kwargs, paged=True)


# Representative schemas for discovery. Live dispatch also specializes the mask,
# window, output dtype, sinks and LSE from the bound plan.
for _dispatcher, _storages, _recipes in (
    (prims_ts_context_wrapper_trace_dispatch, ("fixed", "packed"), ("bf16_q_fp8_kv",)),
    (
        prims_ts_paged_context_wrapper_trace_dispatch,
        ("HND", "NHD"),
        ("bf16_q_fp8_kv", "fp8_q_nvfp4_kv"),
    ),
):
    _dispatcher.templates = _prims_ts_scale_trace_templates(  # type: ignore[attr-defined]
        [
            _mixed_context_trace(
                storage, recipe, "bfloat16", "causal", -1, False, False
            )
            for storage in _storages
            for recipe in _recipes
        ],
        bound=True,
    )


def prims_ts_decode_wrapper_trace_dispatch(**kwargs):
    """Synthesize the exact wrapper schema from its bound plan state."""

    wrapper = kwargs.get("self")
    if wrapper is None:
        raise ValueError(
            "Tracing BatchDecodePagedTSWrapper.run requires the live wrapper's "
            "plan state. Use flashinfer.fi_trace(wrapper.run, ...) instead of "
            "wrapper.run.fi_trace(...)."
        )
    state = getattr(wrapper, "plan_state", None)
    if state is None:
        raise RuntimeError("plan() must be called before run()")
    _reject_prims_ts_quant_output_trace(kwargs, state)
    plan_owns_seq_lens = getattr(state, "planned_seq_lens_kv_device", None) is not None
    run_seq_lens = kwargs.get("seq_lens_kv")
    if plan_owns_seq_lens:
        if run_seq_lens is not None:
            raise ValueError(
                "Tracing BatchDecodePagedTSWrapper.run with plan-owned "
                "sequence lengths requires seq_lens_kv=None"
            )
    elif not isinstance(run_seq_lens, torch.Tensor):
        raise ValueError(
            "Tracing BatchDecodePagedTSWrapper.run without plan-owned "
            "sequence lengths requires a per-run seq_lens_kv tensor"
        )
    required_metadata = (
        "block_tables",
        *(("qo_indptr",) if bool(state.packed_query) else ()),
    )
    _require_bound_trace_tensors(
        kwargs,
        wrapper_name="BatchDecodePagedTSWrapper",
        names=required_metadata,
    )
    combined, out_dtype, q_mode = _fmha_trace_variant(
        kwargs,
        query_param="q",
        cache_param="paged_kv_cache",
        plan_state=state,
    )
    if bool(state.packed_query):
        q_mode = _Q_PACKED
    elif int(state.seq_len_q) > 1:
        q_mode = _Q_FIXED_MULTI
    else:
        q_mode = _Q_FIXED_ONE
    storage_page_size = state.storage_page_size or state.page_size
    runtime_page_size = _fmha_cache_storage_page_size(kwargs.get("paged_kv_cache"))
    if runtime_page_size != storage_page_size:
        raise ValueError(
            "Runtime cache storage page size does not match the wrapper plan"
        )
    encoded_page_size = (
        int(state.page_size) if state.page_size != storage_page_size else 0
    )
    base = _get_prims_ts_decode_wrapper_trace(
        combined=combined,
        out_dtype=out_dtype,
        q_mode=q_mode,
        mask_type=str(state.mask_type),
        window_left=int(state.window_left),
        max_q_len=int(state.seq_len_q),
        max_kv_len=int(state.max_kv_len),
        kv_prefix_mode=str(state.kv_prefix_mode),
        kv_lengths_mode=str(state.kv_lengths_mode),
        plan_owns_seq_lens=plan_owns_seq_lens,
        encoded_page_size=encoded_page_size,
        # Preserve caller permission, not whether this shape actually splits.
        split_kv=bool(dict(getattr(state, "policy", ())).get("split_kv_allowed", True)),
    )
    base = _prims_ts_rescale_threshold_trace(
        base, kwargs, state=state, p_dtype=_prims_ts_decode_p_dtype(kwargs)
    )
    return _prims_ts_scale_trace(base, kwargs, bound=True)


prims_ts_decode_wrapper_trace_dispatch.templates = _prims_ts_scale_trace_templates(  # type: ignore[attr-defined]
    _PRIMS_TS_DECODE_WRAPPER_TRACE_EXAMPLES.values(), bound=True
)


_Q_TOKEN_DTYPE_TAGS = {
    torch.bfloat16: ("bf16", "bfloat16"),
    torch.float16: ("fp16", "float16"),
    torch.float8_e4m3fn: ("fp8", "float8_e4m3fn"),
}

_Q_TOKEN_KV_ABI_DTYPE = {
    "bf16": "bfloat16",
    "fp16": "float16",
    "fp8": "float8_e4m3fn",
    "nvfp4": "uint8",
    "nvfp4_interleaved": "uint8",
}

_Q_TOKEN_Q_TAG_DTYPE = {
    "bf16": "bfloat16",
    "fp16": "float16",
    "fp8": "float8_e4m3fn",
}


def _q_token_kv_block_sparse_dtypes(
    kwargs, plan_config=None
) -> tuple[str, str, str | None]:
    """Return ``(q_tag, kv_abi, explicit_out_dtype)`` identifying the runtime ABI."""

    query = kwargs.get("q")
    q_dtype = getattr(query, "dtype", None) or getattr(plan_config, "q_dtype", None)
    if q_dtype not in _Q_TOKEN_DTYPE_TAGS:
        raise ValueError(
            f"Unsupported QToken query dtype for tracing: {q_dtype!r} "
            "(expected bfloat16, float16, or float8_e4m3fn)"
        )
    q_tag, _ = _Q_TOKEN_DTYPE_TAGS[q_dtype]

    cache = kwargs.get("paged_kv_cache")
    k_cache = cache[0] if isinstance(cache, (tuple, list)) and cache else None
    kv_dtype = getattr(k_cache, "dtype", None) or getattr(plan_config, "kv_dtype", None)
    if kv_dtype is None:
        kv_dtype = q_dtype

    if kv_dtype == torch.uint8:
        kv_scale_factors = kwargs.get("kv_scale_factors")
        if kv_scale_factors is not None or (
            isinstance(query, torch.Tensor)
            and isinstance(k_cache, torch.Tensor)
            and k_cache.shape[-1] * 2 == query.shape[-1]
        ):
            kv_abi = "nvfp4"
        else:
            kv_abi = "nvfp4_interleaved"
    else:
        if kv_dtype not in _Q_TOKEN_DTYPE_TAGS:
            raise ValueError(
                f"Unsupported QToken KV dtype for tracing: {kv_dtype!r} "
                "(expected bfloat16, float16, float8_e4m3fn, or uint8 NVFP4)"
            )
        kv_abi, _ = _Q_TOKEN_DTYPE_TAGS[kv_dtype]

    out = kwargs.get("out")
    requested_out_dtype = kwargs.get("out_dtype")
    if isinstance(out, torch.Tensor):
        out_dtype = out.dtype
    elif isinstance(requested_out_dtype, torch.dtype):
        out_dtype = requested_out_dtype
    elif isinstance(getattr(plan_config, "out_dtype", None), torch.dtype):
        out_dtype = plan_config.out_dtype
    else:
        out_dtype = q_dtype

    explicit_out_dtype: str | None = None
    if (
        out_dtype is not None
        and q_dtype is not None
        and out_dtype != q_dtype
        and out_dtype in (torch.float16, torch.bfloat16)
    ):
        explicit_out_dtype = str(out_dtype).removeprefix("torch.")
    return q_tag, kv_abi, explicit_out_dtype


@lru_cache(maxsize=None)
def _make_prims_ts_q_token_kv_block_sparse_trace(
    *,
    bound: bool,
    packed: bool,
    shared_pattern: bool,
    q_tag: str,
    kv_abi: str,
    out_dtype: str | None,
    use_seq_lens: bool = False,
    routing_dtype: str = "int32",
    kv_block_size: int = 4,
    max_seq_len_kv: int = 1,
    planned_group_size: int = 1,
    split_kv: bool = True,
    fp32_partial_o: bool = False,
    count_current_block_in_topk: bool = True,
) -> TraceTemplate:
    separate_nvfp4 = kv_abi == "nvfp4"
    interleaved_nvfp4 = kv_abi == "nvfp4_interleaved"
    q_dtype_str = _Q_TOKEN_Q_TAG_DTYPE[q_tag]
    kv_dtype_str = _Q_TOKEN_KV_ABI_DTYPE[kv_abi]

    axes: dict[str, Const | Var] = {
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "num_pages": Var(description="Total number of allocated physical KV pages."),
        "page_size": Const(abbrev="ps"),
        "kv_storage_head_dim": Const(
            abbrev="",
            description=(
                "Stored K/V width; head_dim for native, head_dim // 2 for "
                "separate-scale NVFP4, head_dim // 2 + head_dim // 16 for "
                "interleaved NVFP4."
            ),
        ),
        "num_requests": Var(description="Number of requests in block_table."),
        "max_pages_per_seq": Var(description="Fixed page-table column capacity."),
        "block_topk": Const(
            abbrev="topk",
            description="Selected logical sparse KV blocks per query token.",
        ),
        "total_q": Var(description="Total flattened query tokens."),
    }
    if separate_nvfp4:
        axes["kv_scale_groups"] = Var(
            description="NVFP4 scale groups; one per 16 logical values."
        )

    if packed:
        axes["len_qo_indptr"] = Var(description="Packed route offsets length.")
        q_shape = ["total_q", "num_qo_heads", "head_dim"]
    else:
        axes["batch_size"] = Var(description="Number of requests in fixed-Q batch.")
        axes["num_query_groups"] = Var(description="Query groups per request.")
        axes["group_size"] = Const(
            abbrev="g", description="Query tokens per sparse route."
        )
        q_shape = [
            "batch_size",
            "num_query_groups",
            "group_size",
            "num_qo_heads",
            "head_dim",
        ]

    # Both packed and fixed-Q runtime contracts consume flattened per-token
    # indexer and token-metadata tensors of leading extent total_q.
    indexer_shape = (
        ["total_q", "block_topk"]
        if shared_pattern
        else ["total_q", "num_kv_heads", "block_topk"]
    )

    if bound:
        axes["kv_block_size"] = Const(
            abbrev="kb",
            value=kv_block_size,
            description="Planned logical sparse K/V block size in tokens.",
        )
        axes["max_seq_len_kv"] = Const(
            abbrev="maxk",
            value=max_seq_len_kv,
            description="Static maximum visible logical KV length.",
        )
        if packed:
            axes["group_size"] = Const(
                abbrev="g",
                value=planned_group_size,
                description="Maximum query tokens per planned packed route.",
            )

    inputs: dict[str, Tensor | Scalar] = {
        "q": Tensor(q_shape, dtype=q_dtype_str),
        "k_cache": Tensor(
            ["num_pages", "num_kv_heads", "page_size", "kv_storage_head_dim"],
            dtype=kv_dtype_str,
            param="paged_kv_cache",
            tuple_idx=0,
        ),
        "v_cache": Tensor(
            ["num_pages", "num_kv_heads", "page_size", "kv_storage_head_dim"],
            dtype=kv_dtype_str,
            param="paged_kv_cache",
            tuple_idx=1,
        ),
    }
    if separate_nvfp4:
        inputs["k_sf_cache"] = Tensor(
            ["num_pages", "num_kv_heads", "page_size", "kv_scale_groups"],
            dtype="float8_e4m3fn",
            param="kv_scale_factors",
            tuple_idx=0,
        )
        inputs["v_sf_cache"] = Tensor(
            ["num_pages", "num_kv_heads", "page_size", "kv_scale_groups"],
            dtype="float8_e4m3fn",
            param="kv_scale_factors",
            tuple_idx=1,
        )

    inputs["block_table"] = Tensor(["num_requests", "max_pages_per_seq"], dtype="int32")
    inputs["indexer_block_ids"] = Tensor(indexer_shape, dtype="int32")
    if packed or not use_seq_lens:
        inputs["token_to_request"] = Tensor(["total_q"], dtype="int32")
        inputs["query_positions"] = Tensor(["total_q"], dtype=routing_dtype)
    else:
        inputs["seq_lens"] = Tensor(["batch_size"], dtype=routing_dtype)
    if packed:
        inputs["qo_indptr"] = Tensor(["len_qo_indptr"], dtype="int32")
    inputs["sm_scale"] = Scalar("float32", optional=True)
    inputs["v_scale"] = Scalar("float32", optional=True)
    if bound:
        inputs["validate"] = Scalar(
            "bool",
            optional=True,
            description="Whether to validate per-run tensors and metadata.",
        )
    else:
        inputs.update(
            {
                "max_seq_len_kv": Scalar("int32"),
                "group_size": Scalar("int32", optional=True),
                "kv_block_size": Scalar("int32", optional=True),
                "mask_type": Scalar("string", optional=True),
                "split_kv": Scalar("bool", optional=True),
                "partial_o_dtype": Scalar("dtype", optional=True),
                "share_pattern_across_kv_heads": Scalar("bool", optional=True),
                "count_current_block_in_topk": Scalar("bool", optional=True),
                "enable_pdl": Scalar("bool", optional=True),
            }
        )

    constraints = [
        "head_dim in (64, 128, 192, 256)",
        "num_qo_heads % num_kv_heads == 0",
        "page_size > 0",
        "page_size % 4 == 0",
        "block_topk > 0",
    ]
    if separate_nvfp4:
        constraints.append("kv_storage_head_dim * 2 == head_dim")
        constraints.append("kv_scale_groups * 16 == head_dim")
    elif interleaved_nvfp4:
        constraints.append("kv_storage_head_dim == head_dim // 2 + head_dim // 16")
    else:
        constraints.append("kv_storage_head_dim == head_dim")
    if bound:
        constraints.append("kv_block_size in (4, 8, 16, 32, 64, 128)")
        constraints.append("max_seq_len_kv > 0")
    else:
        constraints.append(
            "kv_block_size is None or kv_block_size in (4, 8, 16, 32, 64, 128)"
        )
        constraints.append("mask_type is None or mask_type == 'causal'")
    if packed:
        constraints.append("len_qo_indptr >= 2")
    else:
        constraints.append("total_q == batch_size * num_query_groups * group_size")

    q_layout_tag = (
        "packed" if packed else ("fixed_seq_lens" if use_seq_lens else "fixed")
    )
    routing_tag = "_i64" if routing_dtype == "int64" else ""
    pat_tag = "shared" if shared_pattern else "per_head"
    abi_tag = f"{q_tag}_q_{kv_abi}_kv"
    out_tag = f"_{out_dtype}" if out_dtype else ""
    split_tag = "_no_split" if (bound and not split_kv) else ""
    if bound and fp32_partial_o:
        split_tag += "_fp32_partial_o"
    cur_tag = "_excl_cur" if (bound and not count_current_block_in_topk) else ""
    prefix = (
        f"prims_ts_q_token_kv_block_sparse_{'wrapper_' if bound else ''}"
        f"{q_layout_tag}{routing_tag}_{pat_tag}_{abi_tag}{out_tag}{split_tag}{cur_tag}"
    )
    return TraceTemplate(
        op_type="q_token_kv_block_sparse",
        name_prefix=prefix,
        description=(
            "PrimTS QToken-KvBlock-Sparse-Attention over an HND paged KV cache "
            "with per-query logical block indices and a dense physical page table."
        ),
        axes=axes,
        inputs=inputs,
        outputs={
            "output": Tensor(
                q_shape,
                dtype=out_dtype,
                dtype_from=None if out_dtype else "q",
                param="out",
            )
        },
        constraints=constraints,
        tags=[
            f"q-layout:{'packed' if packed else 'fixed'}",
            "backend:prims-ts",
            "sparse:q-token-kv-block",
            f"pattern-heads:{pat_tag}",
            f"kv-abi:{kv_abi}",
            "kv-cache:paged",
        ],
    )


# Finite representative examples support trace discovery and schema tests;
# live dispatch synthesizes exact templates for all runtime Q/KV ABIs and plans.
_PRIMS_TS_Q_TOKEN_EXAMPLE_ABIS = (
    ("bf16", "bf16", None),
    ("fp8", "fp8", "bfloat16"),
    ("bf16", "nvfp4", None),
    ("bf16", "nvfp4_interleaved", None),
)

_PRIMS_TS_Q_TOKEN_ONE_SHOT_TRACE_EXAMPLES = [
    _make_prims_ts_q_token_kv_block_sparse_trace(
        bound=False,
        packed=packed,
        shared_pattern=shared_pattern,
        q_tag=q_tag,
        kv_abi=kv_abi,
        out_dtype=out_dtype,
        use_seq_lens=use_seq_lens,
        routing_dtype=routing_dtype,
    )
    for packed, use_seq_lens in ((True, False), (False, False), (False, True))
    for shared_pattern in (True, False)
    for routing_dtype in ("int32", "int64")
    for q_tag, kv_abi, out_dtype in _PRIMS_TS_Q_TOKEN_EXAMPLE_ABIS
]


def _validate_q_token_trace_inputs(
    kwargs: dict[str, object], *, packed: bool, kv_abi: str, api_name: str
) -> tuple[bool, str]:
    """Validate QToken routing, packed offsets, and K/V ABI before tracing.

    Returns ``(use_seq_lens, routing_dtype)`` where ``use_seq_lens`` is
    ``True`` only for fixed-Q ``seq_lens`` routing and ``routing_dtype`` is
    ``"int32"`` or ``"int64"``. Rejecting invalid inputs here prevents
    ``FLASHINFER_TRACE_DUMP`` from reserving valid trace names for bad calls.
    """
    seq_lens = kwargs.get("seq_lens")
    token_to_request = kwargs.get("token_to_request")
    query_positions = kwargs.get("query_positions")
    has_explicit_meta = token_to_request is not None or query_positions is not None

    if packed:
        if seq_lens is not None:
            raise ValueError(
                f"Tracing {api_name} in packed mode requires seq_lens=None"
            )
        use_seq_lens = False
    else:
        if seq_lens is not None and has_explicit_meta:
            raise ValueError(
                f"Tracing {api_name} cannot mix seq_lens with token_to_request/query_positions"
            )
        use_seq_lens = seq_lens is not None

    required_tensors = (
        "q",
        "block_table",
        "indexer_block_ids",
        *(("qo_indptr",) if packed else ()),
        *(("seq_lens",) if use_seq_lens else ("token_to_request", "query_positions")),
    )
    missing = [
        name
        for name in required_tensors
        if not isinstance(kwargs.get(name), torch.Tensor)
    ]
    if missing:
        raise ValueError(
            f"Tracing {api_name} requires tensor argument(s): {', '.join(missing)}"
        )

    if packed:
        qo_indptr = kwargs["qo_indptr"]
        assert isinstance(qo_indptr, torch.Tensor)
        if (
            qo_indptr.ndim != 1
            or qo_indptr.dtype != torch.int32
            or qo_indptr.numel() < 2
        ):
            raise ValueError(
                f"Tracing {api_name} requires 1D int32 qo_indptr with length >= 2"
            )

    if use_seq_lens:
        routing_tensor = kwargs["seq_lens"]
        routing_name = "seq_lens"
    else:
        t2r = kwargs["token_to_request"]
        assert isinstance(t2r, torch.Tensor)
        if t2r.dtype != torch.int32:
            raise ValueError(f"Tracing {api_name} requires int32 token_to_request")
        routing_tensor = kwargs["query_positions"]
        routing_name = "query_positions"
    assert isinstance(routing_tensor, torch.Tensor)
    if routing_tensor.dtype == torch.int32:
        routing_dtype = "int32"
    elif routing_tensor.dtype == torch.int64:
        routing_dtype = "int64"
    else:
        raise ValueError(f"Tracing {api_name} requires int32 or int64 {routing_name}")

    q = kwargs["q"]
    assert isinstance(q, torch.Tensor)
    head_dim = int(q.shape[-1])
    cache = kwargs.get("paged_kv_cache")
    if (
        not isinstance(cache, (tuple, list))
        or len(cache) != 2
        or not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in cache)
    ):
        raise ValueError(
            f"Tracing {api_name} requires paged_kv_cache=(k_cache, v_cache) 4D tensors"
        )
    k_width, v_width = int(cache[0].shape[-1]), int(cache[1].shape[-1])
    if kv_abi == "nvfp4":
        expected_width = head_dim // 2
    elif kv_abi == "nvfp4_interleaved":
        expected_width = head_dim // 2 + head_dim // 16
    else:
        expected_width = head_dim
    if k_width != expected_width or v_width != expected_width:
        raise ValueError(
            f"Tracing {api_name} with kv_abi={kv_abi!r} and head_dim={head_dim} "
            f"requires K/V row width {expected_width}, got ({k_width}, {v_width})"
        )

    kv_scale_factors = kwargs.get("kv_scale_factors")
    if kv_abi == "nvfp4":
        if (
            not isinstance(kv_scale_factors, (tuple, list))
            or len(kv_scale_factors) != 2
            or not all(
                isinstance(t, torch.Tensor) and t.dtype == torch.float8_e4m3fn
                for t in kv_scale_factors
            )
        ):
            raise ValueError(
                f"Tracing {api_name} with separate-scale NVFP4 requires "
                "kv_scale_factors=(k_sf, v_sf) as float8_e4m3fn tensors"
            )
    elif kv_scale_factors is not None:
        raise ValueError(
            f"Tracing {api_name} with kv_abi={kv_abi!r} requires kv_scale_factors=None"
        )
    return use_seq_lens, routing_dtype


def prims_ts_q_token_kv_block_sparse_trace_dispatch(**kwargs):
    """Select the one-shot QToken-KvBlock-Sparse-Attention trace template."""

    packed = kwargs.get("qo_indptr") is not None
    shared_pattern = bool(kwargs.get("share_pattern_across_kv_heads", True))
    q_tag, kv_abi, out_dtype = _q_token_kv_block_sparse_dtypes(kwargs)
    use_seq_lens, routing_dtype = _validate_q_token_trace_inputs(
        kwargs,
        packed=packed,
        kv_abi=kv_abi,
        api_name="q_token_kv_block_sparse_attention_with_paged_kv_cache",
    )
    base = _make_prims_ts_q_token_kv_block_sparse_trace(
        bound=False,
        packed=packed,
        shared_pattern=shared_pattern,
        q_tag=q_tag,
        kv_abi=kv_abi,
        out_dtype=out_dtype,
        use_seq_lens=use_seq_lens,
        routing_dtype=routing_dtype,
    )
    q = kwargs.get("q")
    p_dtype = q.dtype if isinstance(q, torch.Tensor) else None
    base = _prims_ts_rescale_threshold_trace(base, kwargs, p_dtype=p_dtype)
    return _prims_ts_scale_trace(
        base, kwargs, names=("sm_scale", "v_scale"), bound=False
    )


prims_ts_q_token_kv_block_sparse_trace_dispatch.templates = (  # type: ignore[attr-defined]
    _prims_ts_scale_trace_templates(
        _PRIMS_TS_Q_TOKEN_ONE_SHOT_TRACE_EXAMPLES,
        names=("sm_scale", "v_scale"),
        bound=False,
    )
)


_PRIMS_TS_Q_TOKEN_WRAPPER_TRACE_EXAMPLES = [
    _make_prims_ts_q_token_kv_block_sparse_trace(
        bound=True,
        packed=packed,
        shared_pattern=shared_pattern,
        q_tag=q_tag,
        kv_abi=kv_abi,
        out_dtype=out_dtype,
        use_seq_lens=use_seq_lens,
        routing_dtype=routing_dtype,
    )
    for packed, use_seq_lens in ((True, False), (False, False), (False, True))
    for shared_pattern in (True, False)
    for routing_dtype in ("int32", "int64")
    for q_tag, kv_abi, out_dtype in _PRIMS_TS_Q_TOKEN_EXAMPLE_ABIS
]


def prims_ts_q_token_kv_block_sparse_wrapper_trace_dispatch(**kwargs):
    """Synthesize the exact trace template for a planned QToken wrapper."""

    wrapper = kwargs.get("self")
    if wrapper is None:
        raise ValueError(
            "Tracing QTokenKvBlockSparsePagedTSWrapper.run requires the live "
            "wrapper's plan config. Use flashinfer.fi_trace(wrapper.run, ...) "
            "instead of wrapper.run.fi_trace(...)."
        )
    config = getattr(wrapper, "config", None)
    if config is None:
        raise RuntimeError("plan() must be called before run()")
    packed = bool(config.packed_query)
    q_tag, kv_abi, out_dtype = _q_token_kv_block_sparse_dtypes(kwargs, config)
    use_seq_lens, routing_dtype = _validate_q_token_trace_inputs(
        kwargs,
        packed=packed,
        kv_abi=kv_abi,
        api_name="QTokenKvBlockSparsePagedTSWrapper.run",
    )
    base = _make_prims_ts_q_token_kv_block_sparse_trace(
        bound=True,
        packed=packed,
        shared_pattern=bool(config.share_pattern_across_kv_heads),
        q_tag=q_tag,
        kv_abi=kv_abi,
        out_dtype=out_dtype,
        use_seq_lens=use_seq_lens,
        routing_dtype=routing_dtype,
        kv_block_size=int(config.kv_block_size),
        max_seq_len_kv=int(config.max_seq_len_kv),
        planned_group_size=int(config.group_size),
        split_kv=bool(config.split_kv),
        fp32_partial_o=bool(config.fp32_partial_o),
        count_current_block_in_topk=bool(config.count_current_block_in_topk),
    )
    prepared = getattr(wrapper, "prepared_plan", None)
    threshold_state = (
        getattr(prepared, "attention_plan", None) if prepared is not None else None
    ) or config
    base = _prims_ts_rescale_threshold_trace(
        base, kwargs, state=threshold_state, p_dtype=q_tag
    )
    return _prims_ts_scale_trace(
        base, kwargs, names=("sm_scale", "v_scale"), bound=True
    )


prims_ts_q_token_kv_block_sparse_wrapper_trace_dispatch.templates = (  # type: ignore[attr-defined]
    _prims_ts_scale_trace_templates(
        _PRIMS_TS_Q_TOKEN_WRAPPER_TRACE_EXAMPLES,
        names=("sm_scale", "v_scale"),
        bound=True,
    )
)


def _with_prims_ts_mla_cp(
    template: TraceTemplate,
    *,
    cp_world: int,
    cp_interleave_size: int,
    zero_empty_rows: bool,
    one_shot: bool = False,
) -> TraceTemplate:
    """Record CP specialization separately from the runtime rank/global lengths."""
    template.axes["cp_world"] = Const(abbrev="", value=cp_world)
    template.axes["cp_interleave_size"] = Const(abbrev="", value=cp_interleave_size)
    template.inputs["cp_rank"] = Scalar("int32", optional=True)
    template.inputs[
        "seq_lens_kv"
    ].description = "Global logical request lengths, including the current Q tokens."
    template.constraints.append("0 <= cp_rank < cp_world")
    if one_shot:
        template.inputs["cp_world"] = Scalar("int32", optional=True)
        template.inputs["cp_interleave_size"] = Scalar("int32", optional=True)
        template.inputs["zero_empty_rows"] = Scalar("bool", optional=True)
    if cp_world != 1 or cp_interleave_size != 1:
        template.name_prefix += f"_cp{cp_world}_i{cp_interleave_size}"
    if cp_world > 1:
        template.axes["zero_empty_rows"] = Const(abbrev="", value=int(zero_empty_rows))
        if not zero_empty_rows:
            template.name_prefix += "_no_zero_empty_rows"
        template.constraints = [
            "min(seq_lens_kv) >= 0" if item == "min(seq_lens_kv) >= 1" else item
            for item in template.constraints
            if item != "max(seq_lens_kv) <= max_kv_len"
        ]
        if "min(seq_lens_kv) >= 0" not in template.constraints:
            template.constraints.append("min(seq_lens_kv) >= 0")
        if not one_shot:
            template.constraints.append(
                "max(seq_lens_kv) // (cp_world * cp_interleave_size) * cp_interleave_size"
                " + min(max(max(seq_lens_kv) % (cp_world * cp_interleave_size)"
                " - cp_rank * cp_interleave_size, 0), cp_interleave_size) <= max_kv_len"
            )
        template.tags.append("context_parallel")
        template.description += (
            " Global token t belongs to (t // cp_interleave_size) % cp_world."
            " Page tables and max_kv_len describe rank-local capacity. Local lengths"
            " must not exceed that capacity. Causal row i uses global prefix"
            " seq_lens_kv[b] - actual_Q + i + 1; packed actual_Q is its qo_indptr delta."
        )
        template.description += (
            " Empty local prefixes produce zero output and, when requested, base-2 LSE -inf."
            if zero_empty_rows
            else " Empty-row results are unspecified; sanitize them before consumption or exclude them from merging."
        )
    return template


@lru_cache(maxsize=None)
def _make_prims_ts_decode_mla_one_shot_trace(
    *,
    rank4_cache: bool,
    packed_query: bool,
    cp_world: int = 1,
    cp_interleave_size: int = 1,
    zero_empty_rows: bool = True,
):
    cache_suffix = "_rank4" if rank4_cache else ""
    q_suffix = "_packed_q" if packed_query else ""
    axes: dict[str, Var | Const] = {
        "workspace_size": Var(description="Optional caller scratch size in bytes."),
        "batch_size": Var(description="Number of MLA decode requests."),
        "num_qo_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "kv_lora_rank": Const(abbrev="ckv"),
        "qk_rope_head_dim": Const(abbrev="kpe"),
        "num_pages": Var(description="Physical MLA cache page capacity."),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(description="Block-table column capacity."),
        "len_qo_indptr": Var(description="Length of cumulative Q offsets."),
    }
    if packed_query:
        axes["total_q"] = Var(description="Total packed query-token count.")
        query_dims = ["total_q", "num_qo_heads", "head_dim_qk"]
        output_dims = ["total_q", "num_qo_heads", "kv_lora_rank"]
    else:
        axes["seq_len_q"] = Const(
            abbrev="sq", description="Fixed query length per request."
        )
        query_dims = ["batch_size", "seq_len_q", "num_qo_heads", "head_dim_qk"]
        output_dims = ["batch_size", "seq_len_q", "num_qo_heads", "kv_lora_rank"]
    if rank4_cache:
        axes["kv_pad_dim"] = Const(
            abbrev="", description="Backwards-compatible singleton KV dimension."
        )
        cache_dims = ["num_pages", "kv_pad_dim", "page_size", "head_dim_qk"]
    else:
        cache_dims = ["num_pages", "page_size", "head_dim_qk"]
    template = TraceTemplate(
        op_type="mla_paged",
        name_prefix=f"prims_ts_decode_mla_one_shot{cache_suffix}{q_suffix}",
        description=(
            "One-shot PrimTS MLA decode over FlashInfer dense page tables. "
            "Packed Q uses [total_q,H,576] with cumulative qo_indptr offsets; "
            "the caller supplies the packed Q bound; omitted local KV capacity is derived before launch."
        ),
        axes=axes,
        inputs={
            "query": Tensor(query_dims),
            "kv_cache": Tensor(cache_dims),
            "kv_lora_rank": Scalar("int32"),
            "qk_rope_head_dim": Scalar("int32"),
            "block_tables": Tensor(["batch_size", "max_pages_per_seq"], dtype="int32"),
            "seq_lens_kv": Tensor(["batch_size"], dtype="int32"),
            "qo_indptr": Tensor(
                ["len_qo_indptr"], dtype="int32", optional=not packed_query
            ),
            "max_q_len": Scalar("int32", optional=True),
            "max_kv_len": Scalar("int32", optional=True),
            "workspace_buffer": Tensor(
                ["workspace_size"], dtype="uint8", optional=True
            ),
            "validate": Scalar("bool", optional=True),
            "softmax_scale": Scalar("float32", optional=True),
            "output_scale": Scalar("float32", optional=True),
            "mask_type": Scalar("string", optional=True),
            "out_dtype": Scalar("dtype", optional=True),
        },
        outputs={"output": Tensor(output_dims, dtype="bfloat16", param="out")},
        constraints=[
            "head_dim_qk == kv_lora_rank + qk_rope_head_dim",
            "kv_lora_rank == 512",
            "qk_rope_head_dim == 64",
            "page_size in (4, 8, 16, 32, 64, 128)",
            *(["kv_pad_dim == 1"] if rank4_cache else []),
            "block_tables.shape[0] == batch_size",
            *(
                [
                    "len_qo_indptr == batch_size + 1",
                    "total_q == qo_indptr[-1].item()",
                ]
                if packed_query
                else ["seq_len_q >= 1"]
            ),
        ],
        tags=["stage:decode", "backend:prims-ts", "status:experimental", "mla"],
    )
    return _with_prims_ts_mla_cp(
        template,
        cp_world=cp_world,
        cp_interleave_size=cp_interleave_size,
        zero_empty_rows=zero_empty_rows,
        one_shot=True,
    )


_PRIMS_TS_DECODE_MLA_ONE_SHOT_TRACES = {
    (rank4_cache, packed_query): _make_prims_ts_decode_mla_one_shot_trace(
        rank4_cache=rank4_cache,
        packed_query=packed_query,
        cp_world=1,
        cp_interleave_size=1,
        zero_empty_rows=True,
    )
    for rank4_cache in (False, True)
    for packed_query in (False, True)
}


def prims_ts_decode_mla_one_shot_trace_dispatch(**kwargs):
    kv_cache = kwargs.get("kv_cache")
    base = _make_prims_ts_decode_mla_one_shot_trace(
        rank4_cache=isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 4,
        packed_query=kwargs.get("qo_indptr") is not None,
        cp_world=int(kwargs.get("cp_world", 1)),
        cp_interleave_size=int(kwargs.get("cp_interleave_size", 1)),
        zero_empty_rows=(
            bool(kwargs.get("zero_empty_rows", True))
            if kwargs.get("cp_world", 1) > 1
            else True
        ),
    )
    query = kwargs.get("query")
    p_dtype = query.dtype if isinstance(query, torch.Tensor) else None
    base = _prims_ts_rescale_threshold_trace(base, kwargs, p_dtype=p_dtype)
    return _prims_ts_scale_trace(base, kwargs)


prims_ts_decode_mla_one_shot_trace_dispatch.templates = _prims_ts_scale_trace_templates(  # type: ignore[attr-defined]
    _PRIMS_TS_DECODE_MLA_ONE_SHOT_TRACES.values(), bound=False
)


def _make_prims_ts_decode_mla_wrapper_trace(
    *,
    rank4_cache: bool,
    packed_query: bool,
    mask_type: str,
    max_q_len: int,
    max_kv_len: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_rescale_threshold_log2: float = 0.0,
    cp_world: int = 1,
    cp_interleave_size: int = 1,
    zero_empty_rows: bool = True,
):
    cache_suffix = "_rank4" if rank4_cache else ""
    q_suffix = "_packed_q" if packed_query else ""
    # A nonzero plan-time rescale threshold selects a different kernel; name it
    # so its traces never alias the exact-rescale plan. Zero keeps old names
    # and avoids importing flashinfer.attention.prims_ts during module init.
    threshold_tags: list[str]
    if (
        type(softmax_rescale_threshold_log2) in (int, float)
        and softmax_rescale_threshold_log2 == 0.0
    ):
        threshold_suffix, threshold_tags, threshold_note = "", [], ""
    else:
        from flashinfer.attention.prims_ts.common.tuning import (
            format_softmax_rescale_threshold_trace_parts,
        )

        threshold_suffix, threshold_tags, threshold_note = (
            format_softmax_rescale_threshold_trace_parts(softmax_rescale_threshold_log2)
        )
    axes: dict[str, Var | Const] = {
        "batch_size": Var(description="Exact number of planned MLA requests."),
        "max_q_len": Const(
            abbrev="maxq",
            value=max_q_len,
            description="Query-length capacity frozen by plan().",
        ),
        "max_kv_len": Const(
            abbrev="maxk",
            value=max_kv_len,
            description="K/V-length capacity frozen by plan().",
        ),
        "causal": Const(
            abbrev="",
            value=int(mask_type == "causal"),
            description="One for a causal plan and zero for a dense plan.",
        ),
        "num_qo_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "kv_lora_rank": Const(
            abbrev="ckv",
            value=kv_lora_rank,
            description="Latent K/V rank frozen by plan().",
        ),
        "qk_rope_head_dim": Const(
            abbrev="kpe",
            value=qk_rope_head_dim,
            description="RoPE head dimension frozen by plan().",
        ),
        "num_pages": Var(description="Physical MLA cache page capacity."),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(description="Per-run block-table column capacity."),
        "len_qo_indptr": Var(description="Length of cumulative Q offsets."),
    }
    if packed_query:
        axes["total_q"] = Var(description="Total packed query-token count.")
        query_dims = ["total_q", "num_qo_heads", "head_dim_qk"]
        output_dims = ["total_q", "num_qo_heads", "kv_lora_rank"]
    else:
        axes["seq_len_q"] = Const(
            abbrev="sq", description="Fixed query length per request."
        )
        query_dims = ["batch_size", "seq_len_q", "num_qo_heads", "head_dim_qk"]
        output_dims = ["batch_size", "seq_len_q", "num_qo_heads", "kv_lora_rank"]
    if rank4_cache:
        axes["kv_pad_dim"] = Const(
            abbrev="", description="Backwards-compatible singleton KV dimension."
        )
        cache_dims = ["num_pages", "kv_pad_dim", "page_size", "head_dim_qk"]
    else:
        cache_dims = ["num_pages", "page_size", "head_dim_qk"]
    template = TraceTemplate(
        op_type="mla_paged",
        name_prefix=(
            f"prims_ts_decode_mla_wrapper{cache_suffix}{q_suffix}_{mask_type}"
            f"{threshold_suffix}"
        ),
        description=(
            "Reusable PrimTS MLA decode wrapper. The plan fixes masks, static "
            "bounds, and exact batch size. Every run supplies page tables and "
            "sequence lengths; packed-Q runs also supply Q offsets."
            f"{threshold_note}"
        ),
        axes=axes,
        inputs={
            "query": Tensor(query_dims),
            "kv_cache": Tensor(cache_dims),
            "block_tables": Tensor(
                ["batch_size", "max_pages_per_seq"],
                dtype="int32",
                description="Required physical page table supplied to run().",
            ),
            "seq_lens_kv": Tensor(
                ["batch_size"],
                dtype="int32",
                description="Required per-request KV lengths supplied to run().",
            ),
            "qo_indptr": Tensor(
                ["len_qo_indptr"],
                dtype="int32",
                optional=not packed_query,
                description="Cumulative Q offsets required by a packed-Q run.",
            ),
            "softmax_scale": Scalar("float32", optional=True),
            "output_scale": Scalar("float32", optional=True),
            "validate": Scalar(
                "bool",
                optional=True,
                description="Whether to validate per-run tensors and metadata values.",
            ),
        },
        outputs={"output": Tensor(output_dims, dtype="bfloat16", param="out")},
        constraints=[
            "head_dim_qk == 576",
            "kv_lora_rank == 512",
            "page_size in (4, 8, 16, 32, 64, 128)",
            "block_tables.shape[0] == batch_size",
            "max_pages_per_seq * page_size >= max_kv_len",
            "min(seq_lens_kv) >= 1",
            "max(seq_lens_kv) <= max_kv_len",
            *(["kv_pad_dim == 1"] if rank4_cache else []),
            *(
                [
                    "len_qo_indptr == batch_size + 1",
                    "total_q == qo_indptr[-1].item()",
                    "max(qo_indptr[1:] - qo_indptr[:-1]) <= max_q_len",
                ]
                if packed_query
                else ["seq_len_q >= 1"]
            ),
        ],
        tags=[
            "stage:decode",
            "backend:prims-ts",
            "status:experimental",
            "mla",
            f"mask:{mask_type}",
            *threshold_tags,
        ],
    )
    return _with_prims_ts_mla_cp(
        template,
        cp_world=cp_world,
        cp_interleave_size=cp_interleave_size,
        zero_empty_rows=zero_empty_rows,
    )


# Finite examples support trace discovery and schema-consistency tests. Bound
# dispatch below synthesizes the exact template from the wrapper's plan state.
_PRIMS_TS_DECODE_MLA_WRAPPER_TRACE_EXAMPLES = {
    (rank4_cache, packed_query): _make_prims_ts_decode_mla_wrapper_trace(
        rank4_cache=rank4_cache,
        packed_query=packed_query,
        mask_type="causal",
        max_q_len=1,
        max_kv_len=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    for rank4_cache in (False, True)
    for packed_query in (False, True)
}


# See _get_prims_ts_decode_wrapper_trace: eviction would only create duplicate
# downstream builders when a previously seen plan identity is traced again.
@lru_cache(maxsize=None)
def _get_prims_ts_decode_mla_wrapper_trace(
    *,
    rank4_cache: bool,
    packed_query: bool,
    mask_type: str,
    max_q_len: int,
    max_kv_len: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_rescale_threshold_log2: float = 0.0,
    cp_world: int = 1,
    cp_interleave_size: int = 1,
    zero_empty_rows: bool = True,
) -> TraceTemplate:
    """Return one stable trace template for a frozen MLA plan identity."""

    return _make_prims_ts_decode_mla_wrapper_trace(
        rank4_cache=rank4_cache,
        packed_query=packed_query,
        mask_type=mask_type,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_rescale_threshold_log2=softmax_rescale_threshold_log2,
        cp_world=cp_world,
        cp_interleave_size=cp_interleave_size,
        zero_empty_rows=zero_empty_rows,
    )


def prims_ts_decode_mla_wrapper_trace_dispatch(**kwargs):
    """Synthesize the exact MLA wrapper schema from its bound plan state."""

    wrapper = kwargs.get("self")
    if wrapper is None:
        raise ValueError(
            "Tracing BatchMLADecodePagedTSWrapper.run requires the live wrapper's "
            "plan state. Use flashinfer.fi_trace(wrapper.run, ...) instead of "
            "wrapper.run.fi_trace(...)."
        )
    state = getattr(wrapper, "plan_state", None)
    if state is None:
        raise RuntimeError("plan() must be called before run()")
    packed_query = bool(state.packed_query)
    cp_world = int(getattr(state, "cp_world", 1))
    required_metadata = (
        "block_tables",
        "seq_lens_kv",
        *(("qo_indptr",) if packed_query else ()),
    )
    _require_bound_trace_tensors(
        kwargs,
        wrapper_name="BatchMLADecodePagedTSWrapper",
        names=required_metadata,
    )
    kv_cache = kwargs.get("kv_cache")
    q_nope = kwargs.get("q_nope")
    mla_p_dtype = q_nope.dtype if isinstance(q_nope, torch.Tensor) else "bf16"
    canonical_threshold = _prims_ts_trace_rescale_threshold(
        kwargs,
        state=state,
        p_dtype=mla_p_dtype,
    )
    base = _get_prims_ts_decode_mla_wrapper_trace(
        rank4_cache=isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 4,
        packed_query=packed_query,
        mask_type=str(state.mask_type),
        max_q_len=int(state.max_q_len),
        max_kv_len=int(state.max_kv_len),
        kv_lora_rank=int(state.kv_lora_rank),
        qk_rope_head_dim=int(state.qk_rope_head_dim),
        softmax_rescale_threshold_log2=canonical_threshold,
        cp_world=cp_world,
        cp_interleave_size=int(getattr(state, "cp_interleave_size", 1)),
        zero_empty_rows=(
            bool(getattr(state, "zero_empty_rows", True)) if cp_world > 1 else True
        ),
    )
    return _prims_ts_scale_trace(base, kwargs, bound=True)


prims_ts_decode_mla_wrapper_trace_dispatch.templates = _prims_ts_scale_trace_templates(  # type: ignore[attr-defined]
    _PRIMS_TS_DECODE_MLA_WRAPPER_TRACE_EXAMPLES.values(), bound=True
)

# ── GQA paged prefill ────────────────────────────────────────────────────────


@torch.no_grad()
def _gqa_paged_prefill_reference(
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale
):
    total_q, num_qo_heads, head_dim = q.shape
    num_pages, page_size, num_kv_heads, _ = k_cache.shape
    len_indptr = qo_indptr.shape[0]

    output = torch.zeros(
        (total_q, num_qo_heads, head_dim), dtype=torch.bfloat16, device=q.device
    )
    lse = torch.full(
        (total_q, num_qo_heads), -float("inf"), dtype=torch.float32, device=q.device
    )

    gqa_ratio = num_qo_heads // num_kv_heads
    q_f32 = q.to(torch.float32)
    k_cache_f32 = k_cache.to(torch.float32)
    v_cache_f32 = v_cache.to(torch.float32)

    for b in range(len_indptr - 1):
        q_start = int(qo_indptr[b].item())
        q_end = int(qo_indptr[b + 1].item())
        kv_start = int(kv_indptr[b].item())
        kv_end = int(kv_indptr[b + 1].item())
        if q_start >= q_end or kv_start >= kv_end:
            continue
        # kv_indices are page IDs. Gather pages and flatten to a token axis.
        page_ids = kv_indices[kv_start:kv_end].to(torch.long)
        k_b = k_cache_f32[page_ids].reshape(-1, num_kv_heads, head_dim)
        v_b = v_cache_f32[page_ids].reshape(-1, num_kv_heads, head_dim)
        num_kv_tokens = k_b.shape[0]
        q_b = q_f32[q_start:q_end]
        delta = num_kv_tokens - q_b.shape[0]
        for q_idx in range(q_b.shape[0]):
            max_kv = min(q_idx + 1 + delta, num_kv_tokens)
            if max_kv <= 0:
                continue
            global_q = q_start + q_idx
            for h in range(num_qo_heads):
                kv_h = h // gqa_ratio
                logits = torch.matmul(q_b[q_idx, h], k_b[:max_kv, kv_h].T) * sm_scale
                lse[global_q, h] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
                attn = torch.softmax(logits, dim=-1)
                output[global_q, h] = torch.matmul(attn, v_b[:max_kv, kv_h]).to(
                    torch.bfloat16
                )

    return output, lse


def _gqa_paged_prefill_init(
    *,
    total_q: int,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    page_size: int = 16,
    num_pages: int = 0,
    len_indptr: int = 0,
    num_kv_indices: int = 0,
    batch_size: int = 4,
    num_pages_per_seq: int = 8,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``BatchPrefillWithPagedKVCacheWrapper.run()``."""
    del num_pages, len_indptr, num_kv_indices
    torch.manual_seed(seed)
    total_pages = batch_size * num_pages_per_seq
    kv_indptr, kv_indices, kv_last = make_paged_kv_indices(
        batch_size, num_pages_per_seq, page_size, device=device
    )
    # Distribute total_q so qo_indptr[-1] == total_q exactly even when
    # total_q is not a multiple of batch_size (the test's constraint
    # `total_q == qo_indptr[-1].item()` would otherwise fail for the
    # earlier integer-division version).
    base = total_q // max(1, batch_size)
    rem = total_q % max(1, batch_size)
    qo_lens = [base + (1 if i < rem else 0) for i in range(batch_size)]
    qo_cum = [0]
    for L in qo_lens:
        qo_cum.append(qo_cum[-1] + L)
    qo_indptr = torch.tensor(qo_cum, dtype=torch.int32, device=device)
    q = torch.randn(
        total_q, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_cache = torch.randn(
        total_pages,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    return {
        # plan() signature: qo_indptr, paged_kv_indptr, paged_kv_indices,
        # paged_kv_last_page_len, num_qo_heads, num_kv_heads, head_dim_qk,
        # page_size, head_dim_vo, causal, ...
        "plan": {
            "qo_indptr": qo_indptr,
            "paged_kv_indptr": kv_indptr,
            "paged_kv_indices": kv_indices,
            "paged_kv_last_page_len": kv_last,
            "num_qo_heads": num_qo_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim_qk": head_dim,
            "head_dim_vo": head_dim,
            "page_size": page_size,
            "causal": True,
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
        },
        "run": {
            "q": q,
            "paged_kv_cache": (k_cache, v_cache),
        },
    }


gqa_paged_prefill_trace = TraceTemplate(
    op_type="gqa_paged",
    name_prefix="gqa_paged_prefill",
    description=(
        "Batched GQA prefill (multi-token per seq, causal) with a paged KV "
        "cache. Adds qo_indptr to gqa_paged_decode's indptr/indices. Wraps "
        "BatchPrefillWithPagedKVCacheWrapper.run()."
    ),
    axes={
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="ps"),
        "len_indptr": Var(description="Length of indptr arrays (batch_size + 1)."),
        "total_q": Var(description="Total number of query tokens."),
        "num_kv_indices": Var(description="Total number of KV page indices."),
        "num_pages": Var(),
    },
    inputs={
        "q": Tensor(["total_q", "num_qo_heads", "head_dim"]),
        "k_cache": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            param="paged_kv_cache",
            tuple_idx=0,
        ),
        "v_cache": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            param="paged_kv_cache",
            tuple_idx=1,
        ),
        "qo_indptr": Tensor(
            ["len_indptr"],
            optional=True,
            description="Query offsets for each sequence. Set during plan(), not run().",
        ),
        "kv_indptr": Tensor(
            ["len_indptr"],
            optional=True,
            description="KV page offsets for each sequence. Set during plan(), not run().",
        ),
        "kv_indices": Tensor(
            ["num_kv_indices"],
            optional=True,
            description="Page IDs for KV cache lookups. Set during plan(), not run().",
        ),
        "sm_scale": Scalar(
            "float32",
            optional=True,
            description="Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run().",
        ),
        "return_lse": Scalar(
            "int32", optional=True, description="Bool: also return LSE."
        ),
    },
    outputs={
        "output": Tensor(["total_q", "num_qo_heads", "head_dim"], dtype_from="q"),
        "lse": Tensor(
            ["total_q", "num_qo_heads"],
            optional=True,
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits.",
        ),
    },
    constraints=[
        "total_q == qo_indptr[-1].item()",
        "num_kv_indices == kv_indptr[-1].item()",
    ],
    tags=["stage:prefill", "status:verified"],
    reference=_gqa_paged_prefill_reference,
    init=_gqa_paged_prefill_init,
)

# ── GQA ragged prefill ───────────────────────────────────────────────────────


@torch.no_grad()
def _gqa_ragged_prefill_reference(q, k, v, qo_indptr, kv_indptr, sm_scale):
    total_q, num_qo_heads, head_dim = q.shape
    total_kv, num_kv_heads, _ = k.shape
    len_indptr = qo_indptr.shape[0]

    output = torch.zeros(
        (total_q, num_qo_heads, head_dim), dtype=torch.bfloat16, device=q.device
    )
    lse = torch.full(
        (total_q, num_qo_heads), -float("inf"), dtype=torch.float32, device=q.device
    )

    gqa_ratio = num_qo_heads // num_kv_heads
    q_f32 = q.to(torch.float32)
    k_f32 = k.to(torch.float32)
    v_f32 = v.to(torch.float32)

    for b in range(len_indptr - 1):
        q_start = int(qo_indptr[b].item())
        q_end = int(qo_indptr[b + 1].item())
        kv_start = int(kv_indptr[b].item())
        kv_end = int(kv_indptr[b + 1].item())
        if q_start >= q_end or kv_start >= kv_end:
            continue
        q_b = q_f32[q_start:q_end]  # [S, num_qo_heads, head_dim]
        k_b = k_f32[kv_start:kv_end]  # [T, num_kv_heads, head_dim]
        v_b = v_f32[kv_start:kv_end]
        num_q_tokens = q_b.shape[0]
        num_kv_tokens = k_b.shape[0]
        delta = num_kv_tokens - num_q_tokens
        for q_idx in range(num_q_tokens):
            max_kv = min(q_idx + 1 + delta, num_kv_tokens)
            if max_kv <= 0:
                continue
            global_q = q_start + q_idx
            for h in range(num_qo_heads):
                kv_h = h // gqa_ratio
                logits = torch.matmul(q_b[q_idx, h], k_b[:max_kv, kv_h].T) * sm_scale
                lse[global_q, h] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
                attn = torch.softmax(logits, dim=-1)
                output[global_q, h] = torch.matmul(attn, v_b[:max_kv, kv_h]).to(
                    torch.bfloat16
                )

    return output, lse


def _gqa_ragged_init(
    *,
    total_q: int,
    total_kv: int = 512,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    batch_size: int = 4,
    len_indptr: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``BatchPrefillWithRaggedKVCacheWrapper.run()``.

    Distributes ``total_q`` and ``total_kv`` across ``batch_size`` sequences
    so the indptr tails equal the totals exactly (otherwise the trace's
    ``total_q == qo_indptr[-1]`` constraint can fail for non-divisible
    inputs).
    """
    del len_indptr
    torch.manual_seed(seed)

    def _split_into_indptr(total: int) -> torch.Tensor:
        base = total // max(1, batch_size)
        rem = total % max(1, batch_size)
        cum = [0]
        for i in range(batch_size):
            cum.append(cum[-1] + base + (1 if i < rem else 0))
        return torch.tensor(cum, dtype=torch.int32, device=device)

    qo_indptr = _split_into_indptr(total_q)
    kv_indptr = _split_into_indptr(total_kv)
    q = torch.randn(
        total_q, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k = torch.randn(
        total_kv, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    v = torch.randn_like(k)
    return {
        # plan() signature: qo_indptr, kv_indptr, num_qo_heads,
        # num_kv_heads, head_dim_qk, head_dim_vo, causal, ...
        "plan": {
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "num_qo_heads": num_qo_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim_qk": head_dim,
            "head_dim_vo": head_dim,
            "causal": True,
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
        },
        "run": {"q": q, "k": k, "v": v},
    }


gqa_ragged_prefill_trace = TraceTemplate(
    op_type="gqa_ragged",
    name_prefix="gqa_ragged",
    description=(
        "Batched GQA prefill (causal) with contiguous (non-paged) K/V tensors "
        "and qo_indptr/kv_indptr offsets baked in at plan() time. Wraps "
        "BatchPrefillWithRaggedKVCacheWrapper.run()."
    ),
    axes={
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "len_indptr": Var(description="Length of indptr arrays (batch_size + 1)."),
        "total_q": Var(description="Total number of query tokens."),
        "total_kv": Var(description="Total key-value tokens across all sequences."),
    },
    inputs={
        "q": Tensor(["total_q", "num_qo_heads", "head_dim"]),
        "k": Tensor(["total_kv", "num_kv_heads", "head_dim"]),
        "v": Tensor(["total_kv", "num_kv_heads", "head_dim"]),
        "qo_indptr": Tensor(
            ["len_indptr"],
            optional=True,
            description="Query offsets for each sequence. Set during plan(), not run().",
        ),
        "kv_indptr": Tensor(
            ["len_indptr"],
            optional=True,
            description="Key-value offsets for each sequence. Set during plan(), not run().",
        ),
        "sm_scale": Scalar(
            "float32",
            optional=True,
            description="Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run().",
        ),
        "return_lse": Scalar(
            "int32", optional=True, description="Bool: also return LSE."
        ),
    },
    outputs={
        "output": Tensor(
            ["total_q", "num_qo_heads", "head_dim"],
            dtype_from="q",
            description="Attention output tensor.",
        ),
        "lse": Tensor(
            ["total_q", "num_qo_heads"],
            optional=True,
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits.",
        ),
    },
    constraints=[
        "total_q == qo_indptr[-1].item()",
        "total_kv == kv_indptr[-1].item()",
    ],
    tags=["stage:prefill", "status:verified"],
    reference=_gqa_ragged_prefill_reference,
    init=_gqa_ragged_init,
)

# ── MLA paged decode (DeepSeek-V3 style) ─────────────────────────────────────


@torch.no_grad()
def _mla_paged_decode_reference(
    q_nope,
    q_pe,
    ckv_cache,
    kpe_cache,
    kv_indptr,
    kv_indices,
    sm_scale,
    ckv_scale=None,
    ckv_scale_arr=None,
    kpe_scale=None,
    return_lse=False,
):
    del return_lse
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    _, _, head_dim_kpe = q_pe.shape

    # [num_pages, page_size, head_dim_*] — keep the page dim; flatten after gather.
    Kc_all = ckv_cache.to(torch.float32)
    Kp_all = kpe_cache.to(torch.float32)
    if ckv_cache.dtype == torch.float8_e4m3fn:
        if (ckv_scale is None) == (ckv_scale_arr is None):
            raise ValueError(
                "Exactly one of ckv_scale or ckv_scale_arr is required for FP8 KV cache"
            )
        if kpe_scale is None:
            raise ValueError("kpe_scale is required for FP8 KV cache")
        if ckv_scale_arr is not None:
            Kc_all = (
                Kc_all.reshape(*Kc_all.shape[:-1], head_dim_ckv // 128, 128)
                * ckv_scale_arr.unsqueeze(-1)
            ).reshape_as(Kc_all)
        else:
            Kc_all *= float(ckv_scale)
        Kp_all *= float(kpe_scale)

    output = torch.zeros(
        (batch_size, num_qo_heads, head_dim_ckv),
        dtype=torch.bfloat16,
        device=q_nope.device,
    )
    lse = torch.full(
        (batch_size, num_qo_heads),
        -float("inf"),
        dtype=torch.float32,
        device=q_nope.device,
    )

    for b in range(batch_size):
        page_beg = int(kv_indptr[b].item())
        page_end = int(kv_indptr[b + 1].item())
        if page_beg >= page_end:
            output[b].zero_()
            continue
        # kv_indices are page IDs; gather pages then flatten to a token axis.
        page_ids = kv_indices[page_beg:page_end].to(torch.long)
        Kc = Kc_all[page_ids].reshape(-1, head_dim_ckv)  # [L, head_dim_ckv]
        Kp = Kp_all[page_ids].reshape(-1, head_dim_kpe)  # [L, head_dim_kpe]
        qn = q_nope[b].to(torch.float32)  # [num_qo_heads, head_dim_ckv]
        qp = q_pe[b].to(torch.float32)  # [num_qo_heads, head_dim_kpe]
        logits = ((qn @ Kc.T) + (qp @ Kp.T)) * sm_scale  # [num_qo_heads, L]
        lse[b] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
        output[b] = (torch.softmax(logits, dim=-1) @ Kc).to(torch.bfloat16)

    return output, lse


def _mla_paged_decode_init(
    *,
    batch_size: int,
    num_qo_heads: int = 16,
    head_dim_ckv: int = 512,
    head_dim_kpe: int = 64,
    page_size: int = 64,
    num_pages: int = 0,
    num_pages_per_seq: int = 4,
    len_indptr: int = 0,
    num_kv_indices: int = 0,
    ckv_scale_groups: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``BatchMLAPagedAttentionWrapper.run()``.

    Sourced from ``tests/trace/example.py`` MLA section. Default
    ``num_qo_heads=16`` matches DeepSeek-V3 TP=8.
    """
    del num_pages, len_indptr, num_kv_indices, ckv_scale_groups
    torch.manual_seed(seed)
    total_pages = batch_size * num_pages_per_seq
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
    kv_indptr, kv_indices, _ = make_paged_kv_indices(
        batch_size, num_pages_per_seq, page_size, device=device
    )
    kv_len = torch.full(
        (batch_size,),
        num_pages_per_seq * page_size,
        dtype=torch.int32,
        device=device,
    )
    q_nope = torch.randn(
        batch_size, num_qo_heads, head_dim_ckv, dtype=torch.bfloat16, device=device
    )
    q_pe = torch.randn(
        batch_size, num_qo_heads, head_dim_kpe, dtype=torch.bfloat16, device=device
    )
    ckv_cache = torch.randn(
        total_pages, page_size, head_dim_ckv, dtype=torch.bfloat16, device=device
    )
    kpe_cache = torch.randn(
        total_pages, page_size, head_dim_kpe, dtype=torch.bfloat16, device=device
    )
    return {
        # plan() signature: qo_indptr, kv_indptr, kv_indices, kv_len_arr,
        # num_heads, head_dim_ckv, head_dim_kpe, page_size, causal, ...
        "plan": {
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "kv_len_arr": kv_len,
            "num_heads": int(num_qo_heads),
            "head_dim_ckv": int(head_dim_ckv),
            "head_dim_kpe": int(head_dim_kpe),
            "page_size": int(page_size),
            "causal": False,
            # tests/attention/test_deepseek_mla.py scales by the pre-absorption
            # QK dimension: qk_nope_head_dim(128) + head_dim_kpe.
            "sm_scale": 1.0 / ((128 + head_dim_kpe) ** 0.5),
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
        },
        "run": {
            "q_nope": q_nope,
            "q_pe": q_pe,
            "ckv_cache": ckv_cache,
            "kpe_cache": kpe_cache,
        },
    }


class _MLAPagedDecodeTraceTemplate(TraceTemplate):
    """Normalize planned MLA structural inputs into the stable split schema."""

    def build_fi_trace_fn(self, fi_api):
        base_fi_trace = super().build_fi_trace_fn(fi_api)

        def fi_trace(save_dir=None, name=None, **kwargs):
            from flashinfer.mla._batch_mla._contracts import (
                _resolve_structural_mla_input,
            )

            contract = getattr(kwargs.get("self"), "_input_contract", None)
            head_dim_ckv = kwargs.get("head_dim_ckv")
            head_dim_kpe = kwargs.get("head_dim_kpe")
            if head_dim_ckv is None and contract is not None:
                head_dim_ckv = contract.head_dim_ckv
            if head_dim_kpe is None and contract is not None:
                head_dim_kpe = contract.head_dim_kpe
            widths = (
                None
                if head_dim_ckv is None or head_dim_kpe is None
                else (int(head_dim_ckv), int(head_dim_kpe))
            )
            query = kwargs.get("query")
            if query is not None:
                q_nope, q_pe = _resolve_structural_mla_input(
                    query, desired="split", widths=widths, name="query"
                )
                kwargs["q_nope"] = q_nope
                kwargs["q_pe"] = q_pe
            kv_cache = kwargs.get("kv_cache")
            if kv_cache is not None:
                ckv_cache, kpe_cache = _resolve_structural_mla_input(
                    kv_cache, desired="split", widths=widths, name="KV cache"
                )
                kwargs["ckv_cache"] = ckv_cache
                kwargs["kpe_cache"] = kpe_cache
            return base_fi_trace(save_dir=save_dir, name=name, **kwargs)

        return fi_trace


mla_paged_decode_trace = _MLAPagedDecodeTraceTemplate(
    op_type="mla_paged",
    name_prefix="mla_paged_decode",
    description=(
        "Batched MLA decode (DeepSeek-V2/V3/R1). Query and KV are split into "
        "NoPE (ckv, head_dim_ckv=512) and RoPE (kpe, head_dim_kpe=64) parts: "
        "inputs are (q_nope, q_pe) and (ckv_cache, kpe_cache). "
        "Wraps BatchMLAPagedAttentionWrapper.run() post matrix-absorption."
    ),
    axes={
        "batch_size": Var(),
        "num_qo_heads": Const(
            description="Number of query heads after tensor parallel split.",
            abbrev="h",
        ),
        "head_dim_ckv": Const(abbrev="ckv"),
        "head_dim_kpe": Const(abbrev="kpe"),
        "page_size": Const(abbrev="ps"),
        "ckv_scale_groups": Var(description="Number of 128-channel CKV scale groups."),
        "num_pages": Var(
            description="Total number of allocated pages in the KV cache."
        ),
        "len_indptr": Var(description="Length of kv_indptr array."),
        "num_kv_indices": Var(description="Total number of KV page indices."),
    },
    inputs={
        "q_nope": Tensor(
            ["batch_size", "num_qo_heads", "head_dim_ckv"],
            description="Query tensor without positional encoding component.",
        ),
        "q_pe": Tensor(
            ["batch_size", "num_qo_heads", "head_dim_kpe"],
            description="Query positional encoding component.",
        ),
        "ckv_cache": Tensor(
            ["num_pages", "page_size", "head_dim_ckv"],
            description="Compressed key-value cache.",
        ),
        "kpe_cache": Tensor(
            ["num_pages", "page_size", "head_dim_kpe"],
            description="Key positional encoding cache.",
        ),
        "kv_indptr": Tensor(
            ["len_indptr"],
            optional=True,
            description="KV page offsets for each sequence. Set during plan(), not run().",
        ),
        "kv_indices": Tensor(
            ["num_kv_indices"],
            optional=True,
            description="Page indices for KV cache lookups. Set during plan(), not run().",
        ),
        "sm_scale": Scalar(
            "float32",
            optional=True,
            description=(
                "Softmax scale. Default is (1/sqrt(128 + 64) = 1/sqrt(192)), "
                "based on head dimensions before matrix absorption. Set during plan(), not run()."
            ),
        ),
        "ckv_scale": Scalar(
            "float32",
            optional=True,
            description=(
                "Per-tensor dequantization scale for the compressed-KV cache when "
                "kv_data_type is FP8 (real = quantized * ckv_scale). Exactly one "
                "of ckv_scale or ckv_scale_arr is required for the FP8 KV cache "
                "path. Set during run(), not plan()."
            ),
        ),
        "ckv_scale_arr": Tensor(
            ["num_pages", "page_size", "ckv_scale_groups"],
            dtype="float32",
            optional=True,
            description=(
                "Per-token, per-128-channel CKV dequantization scales for the FP8 "
                "KV cache path. Exactly one of ckv_scale or ckv_scale_arr is required."
            ),
        ),
        "kpe_scale": Scalar(
            "float32",
            optional=True,
            description=(
                "Per-tensor dequantization scale for the rope-K cache when "
                "kv_data_type is FP8 (real = quantized * kpe_scale). Required "
                "with either CKV scale representation. Set during run(), not plan()."
            ),
        ),
        "return_lse": Scalar(
            "int32", optional=True, description="Bool: also return LSE."
        ),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "num_qo_heads", "head_dim_ckv"],
            dtype_from="q_nope",
        ),
        "lse": Tensor(
            ["batch_size", "num_qo_heads"],
            optional=True,
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits.",
        ),
    },
    constraints=[
        "len_indptr == batch_size + 1",
        "num_kv_indices == kv_indptr[-1].item()",
    ],
    tags=["stage:decode", "status:verified"],
    reference=_mla_paged_decode_reference,
    init=_mla_paged_decode_init,
)

# ── MLA paged prefill (DeepSeek-V3 style, causal) ────────────────────────────


@torch.no_grad()
def _mla_paged_prefill_reference(
    q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale
):
    total_q, num_qo_heads, head_dim_ckv = q_nope.shape
    _, _, head_dim_kpe = q_pe.shape
    len_indptr = qo_indptr.shape[0]

    # [num_pages, page_size, head_dim_*] — keep the page dim; flatten after gather.
    Kc_all = ckv_cache.to(torch.float32)
    Kp_all = kpe_cache.to(torch.float32)

    output = torch.zeros(
        (total_q, num_qo_heads, head_dim_ckv),
        dtype=torch.bfloat16,
        device=q_nope.device,
    )
    lse = torch.full(
        (total_q, num_qo_heads),
        -float("inf"),
        dtype=torch.float32,
        device=q_nope.device,
    )

    for b in range(len_indptr - 1):
        q_start = int(qo_indptr[b].item())
        q_end = int(qo_indptr[b + 1].item())
        kv_start = int(kv_indptr[b].item())
        kv_end = int(kv_indptr[b + 1].item())
        if q_start >= q_end or kv_start >= kv_end:
            continue
        # kv_indices are page IDs; gather pages then flatten to a token axis.
        page_ids = kv_indices[kv_start:kv_end].to(torch.long)
        Kc = Kc_all[page_ids].reshape(-1, head_dim_ckv)  # [L, head_dim_ckv]
        Kp = Kp_all[page_ids].reshape(-1, head_dim_kpe)  # [L, head_dim_kpe]
        num_kv_tokens = Kc.shape[0]
        qn_b = q_nope[q_start:q_end].to(
            torch.float32
        )  # [S, num_qo_heads, head_dim_ckv]
        qp_b = q_pe[q_start:q_end].to(torch.float32)  # [S, num_qo_heads, head_dim_kpe]
        seq_len = q_end - q_start
        delta = num_kv_tokens - seq_len
        for q_idx in range(seq_len):
            max_kv = min(q_idx + 1 + delta, num_kv_tokens)
            if max_kv <= 0:
                continue
            global_q = q_start + q_idx
            qn = qn_b[q_idx]  # [num_qo_heads, head_dim_ckv]
            qp = qp_b[q_idx]  # [num_qo_heads, head_dim_kpe]
            logits = ((qn @ Kc[:max_kv].T) + (qp @ Kp[:max_kv].T)) * sm_scale
            lse[global_q] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
            output[global_q] = (torch.softmax(logits, dim=-1) @ Kc[:max_kv]).to(
                torch.bfloat16
            )

    return output, lse


def _mla_paged_prefill_init(
    *,
    total_q: int,
    batch_size: int = 4,
    num_qo_heads: int = 16,
    head_dim_ckv: int = 512,
    head_dim_kpe: int = 64,
    page_size: int = 64,
    num_pages: int = 0,
    num_pages_per_seq: int = 4,
    len_indptr: int = 0,
    num_kv_indices: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``BatchMLAPagedAttentionWrapper.run()`` (prefill).

    Distinct from the decode init in two ways: ``total_q`` is the
    *summed* query token count across the batch (not the batch_size),
    and ``qo_indptr`` is built so its tail equals ``total_q``. KV-side
    layout is the same uniform-pages-per-seq pattern as decode.
    Sourced from ``tests/attention/test_deepseek_mla.py`` (prefill
    fixture).
    """
    del num_pages, len_indptr, num_kv_indices
    torch.manual_seed(seed)
    total_pages = batch_size * num_pages_per_seq
    # Distribute total_q across batch_size sequences (last seq absorbs the
    # remainder so qo_indptr[-1] == total_q exactly).
    base = total_q // max(1, batch_size)
    rem = total_q % max(1, batch_size)
    qo_lens = [base + (1 if i < rem else 0) for i in range(batch_size)]
    qo_cum = [0]
    for L in qo_lens:
        qo_cum.append(qo_cum[-1] + L)
    qo_indptr = torch.tensor(qo_cum, dtype=torch.int32, device=device)

    kv_indptr, kv_indices, _ = make_paged_kv_indices(
        batch_size, num_pages_per_seq, page_size, device=device
    )
    kv_len = torch.full(
        (batch_size,),
        num_pages_per_seq * page_size,
        dtype=torch.int32,
        device=device,
    )
    q_nope = torch.randn(
        total_q, num_qo_heads, head_dim_ckv, dtype=torch.bfloat16, device=device
    )
    q_pe = torch.randn(
        total_q, num_qo_heads, head_dim_kpe, dtype=torch.bfloat16, device=device
    )
    ckv_cache = torch.randn(
        total_pages, page_size, head_dim_ckv, dtype=torch.bfloat16, device=device
    )
    kpe_cache = torch.randn(
        total_pages, page_size, head_dim_kpe, dtype=torch.bfloat16, device=device
    )
    return {
        # plan() signature: qo_indptr, kv_indptr, kv_indices, kv_len_arr,
        # num_heads, head_dim_ckv, head_dim_kpe, page_size, causal, ...
        "plan": {
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "kv_len_arr": kv_len,
            "num_heads": int(num_qo_heads),
            "head_dim_ckv": int(head_dim_ckv),
            "head_dim_kpe": int(head_dim_kpe),
            "page_size": int(page_size),
            "causal": True,
            # tests/attention/test_deepseek_mla.py scales by the pre-absorption
            # QK dimension: qk_nope_head_dim(128) + head_dim_kpe.
            "sm_scale": 1.0 / ((128 + head_dim_kpe) ** 0.5),
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
        },
        "run": {
            "q_nope": q_nope,
            "q_pe": q_pe,
            "ckv_cache": ckv_cache,
            "kpe_cache": kpe_cache,
        },
    }


mla_paged_prefill_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="mla_paged_prefill",
    description=(
        "Batched MLA prefill (multi-token per seq, causal). Same "
        "(q_nope, q_pe) / (ckv_cache, kpe_cache) split as mla_paged_decode "
        "plus qo_indptr for variable query lengths."
    ),
    axes={
        "num_qo_heads": Const(
            description="Number of query heads after tensor parallel split.",
            abbrev="h",
        ),
        "head_dim_ckv": Const(abbrev="ckv"),
        "head_dim_kpe": Const(abbrev="kpe"),
        "page_size": Const(abbrev="ps"),
        "total_q": Var(description="Total number of query tokens."),
        "num_pages": Var(
            description="Total number of allocated pages in the KV cache."
        ),
        "len_indptr": Var(description="Length of indptr arrays (batch_size + 1)."),
        "num_kv_indices": Var(description="Total number of KV page indices."),
    },
    inputs={
        "q_nope": Tensor(
            ["total_q", "num_qo_heads", "head_dim_ckv"],
            description="Query tensor without positional encoding component.",
        ),
        "q_pe": Tensor(
            ["total_q", "num_qo_heads", "head_dim_kpe"],
            description="Query positional encoding component.",
        ),
        "ckv_cache": Tensor(
            ["num_pages", "page_size", "head_dim_ckv"],
            description="Compressed key-value cache.",
        ),
        "kpe_cache": Tensor(
            ["num_pages", "page_size", "head_dim_kpe"],
            description="Key positional encoding cache.",
        ),
        "qo_indptr": Tensor(
            ["len_indptr"],
            description="Query token offsets for each sequence.",
        ),
        "kv_indptr": Tensor(
            ["len_indptr"],
            description="KV page offsets for each sequence.",
        ),
        "kv_indices": Tensor(
            ["num_kv_indices"],
            description="Page indices for KV cache lookups.",
        ),
        "sm_scale": Scalar(
            "float32",
            description=(
                "Softmax scale. Default is (1/sqrt(128 + 64) = 1/sqrt(192)), "
                "based on head dimensions before matrix absorption."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["total_q", "num_qo_heads", "head_dim_ckv"], dtype_from="q_nope"
        ),
        "lse": Tensor(
            ["total_q", "num_qo_heads"],
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits.",
        ),
    },
    constraints=[
        "total_q == qo_indptr[-1].item()",
        "num_kv_indices == kv_indptr[-1].item()",
    ],
    tags=["stage:prefill", "status:verified"],
    reference=_mla_paged_prefill_reference,
    init=_mla_paged_prefill_init,
)

# ── DSA (Dense Sparse Attention) paged ────────────────────────────────────────


@torch.no_grad()
def _dsa_paged_reference(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    """
    Batched Native Sparse Attention (DSA) reference implementation.

    Uses sparse_indices to select top-K KV cache entries per token.
    Values of -1 in sparse_indices indicate padding (ignored).
    """
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    device = q_nope.device

    # Squeeze page dimension when page_size=1; otherwise flatten pages.
    Kc_all = ckv_cache.reshape(-1, head_dim_ckv).to(torch.float32)
    Kp_all = kpe_cache.reshape(-1, head_dim_kpe).to(torch.float32)

    output = torch.zeros(
        (num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.full(
        (num_tokens, num_qo_heads), -float("inf"), dtype=torch.float32, device=device
    )

    for t in range(num_tokens):
        indices = sparse_indices[t]
        valid_mask = indices != -1
        valid_indices = indices[valid_mask]
        if valid_indices.numel() == 0:
            output[t].zero_()
            continue
        tok_idx = valid_indices.to(torch.long)
        Kc = Kc_all[tok_idx]
        Kp = Kp_all[tok_idx]
        qn = q_nope[t].to(torch.float32)
        qp = q_pe[t].to(torch.float32)
        logits = (qn @ Kc.T) + (qp @ Kp.T)
        logits_scaled = logits * sm_scale
        lse[t] = torch.logsumexp(logits_scaled, dim=-1) / math.log(2.0)
        attn = torch.softmax(logits_scaled, dim=-1)
        output[t] = (attn @ Kc).to(torch.bfloat16)

    return output, lse


dsa_paged_trace = TraceTemplate(
    op_type="dsa_paged",
    name_prefix="dsa_sparse_attention",
    description=(
        "DSA (Dense Sparse Attention): MLA latent layout + per-query top-K "
        "selection via sparse_indices (-1 = padding). Covers decode and "
        "prefill; no kv_indptr/indices."
    ),
    axes={
        "num_tokens": Var(
            description="Number of tokens (batch_size for decode, total_num_tokens for prefill)."
        ),
        "num_qo_heads": Const(
            description="Number of query heads after tensor parallel split.",
            abbrev="h",
        ),
        "head_dim_ckv": Const(
            description="Compressed KV head dimension.",
            abbrev="ckv",
        ),
        "head_dim_kpe": Const(
            description="Key positional encoding dimension.",
            abbrev="kpe",
        ),
        "topk": Const(
            description="Number of top-K KV cache entries selected for sparse attention.",
            abbrev="topk",
        ),
        "page_size": Const(
            description="Page size for KV cache.",
            abbrev="ps",
        ),
        "num_pages": Var(
            description="Total number of allocated pages in the KV cache."
        ),
    },
    inputs={
        "q_nope": Tensor(
            ["num_tokens", "num_qo_heads", "head_dim_ckv"],
            description="Query tensor without positional encoding component.",
        ),
        "q_pe": Tensor(
            ["num_tokens", "num_qo_heads", "head_dim_kpe"],
            description="Query positional encoding component.",
        ),
        "ckv_cache": Tensor(
            ["num_pages", "page_size", "head_dim_ckv"],
            description="Compressed key-value cache.",
        ),
        "kpe_cache": Tensor(
            ["num_pages", "page_size", "head_dim_kpe"],
            description="Key positional encoding cache.",
        ),
        "sparse_indices": Tensor(
            ["num_tokens", "topk"],
            description="Sparse indices selecting top-K KV cache entries per token. -1 = padding.",
        ),
        "sm_scale": Scalar(
            "float32",
            description=(
                "Softmax scale. For MLA pre-absorption: 1/sqrt(head_dim_qk + head_dim_kpe)."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "num_qo_heads", "head_dim_ckv"],
            dtype_from="q_nope",
            description="Attention output tensor.",
        ),
        "lse": Tensor(
            ["num_tokens", "num_qo_heads"],
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits.",
        ),
    },
    constraints=[
        "sparse_indices.shape[0] == num_tokens",
        "sparse_indices.shape[-1] == topk",
        "ckv_cache.shape[1] == page_size",
    ],
    tags=["status:verified", "sparse:topk"],
    reference=_dsa_paged_reference,
)


# ── Sparse MLA SM120 (DSv4 + DSv3.2 families) ─────────────────────────────────

sparse_mla_sm120_paged_trace = TraceTemplate(
    op_type="sparse_mla_paged_sm120",
    name_prefix="sparse_mla_sm120_paged",
    description=(
        "Sparse-MLA paged attention on SM120. Byte-packed FP8 KV cache + "
        "per-token top-K paged slot IDs + optional attn_sink (per-head "
        "pre-softmax bias). Supports optional dual-cache mode "
        "(extra_kv_cache + extra_indices + extra_topk_length) for DSv4 "
        "C4A / C128A layers, sharing a single online-softmax denominator "
        "across both caches. The 576-dim inline-scale cache supports DSv3.2 "
        "power-of-2 FP32 scales and GLM arbitrary FP32 scales. "
        "Auto-dispatches decode (num_tokens <= 64) vs "
        "prefill internally. This is the backend trace for the SM120 sparse "
        "MLA implementation routed by flashinfer.mla APIs."
    ),
    axes={
        "num_tokens": Var(description="Number of query tokens (batch * s_q)."),
        "num_heads": Const(
            description="Number of query heads after TP split.", abbrev="h"
        ),
        "head_dim_qk": Const(
            description="Query head dim. 512 = DSv4 family, 576 = DSv3.2/GLM family.",
            abbrev="dqk",
        ),
        "head_dim_v": Const(
            description="Value head dim. 512 for both DSV3_2 and DSV4.",
            abbrev="dv",
        ),
        "topk": Const(
            description="Number of top-K paged slots per query token.",
            abbrev="topk",
        ),
        "page_block_size": Const(
            description="KV cache page block size (64 for both DSV4 and DSV3_2).",
            abbrev="ps",
        ),
        "num_pages": Var(description="Total allocated pages in the KV cache."),
        "extra_num_pages": Var(
            description="Pages in the optional secondary KV cache (dual-cache mode)."
        ),
        "extra_topk": Const(
            description="Top-K width for the secondary cache. 0 = single-cache.",
            abbrev="xtopk",
        ),
        "extra_page_block_size": Const(
            description="Page block size of the secondary cache (may differ from main).",
            abbrev="xps",
        ),
        "kv_bytes_per_token": Const(
            description="Byte-packed FP8 token stride (weights + interleaved scales).",
            abbrev="kvb",
        ),
    },
    inputs={
        "q": Tensor(
            ["num_tokens", "num_heads", "head_dim_qk"],
            description="Query tensor, dtype bf16.",
        ),
        "kv_cache": Tensor(
            ["num_pages", "page_block_size", "1", "kv_bytes_per_token"],
            dtype="uint8",
            description=(
                "Paged main KV cache. Byte-packed FP8 (weights + interleaved scales). "
                "The h_kv=1 axis is kept for shape compatibility with FlashMLA layouts."
            ),
        ),
        "indices": Tensor(
            ["num_tokens", "topk"],
            dtype="int32",
            description="Paged slot IDs per query token. -1 marks invalid / out-of-window.",
        ),
        "output": Tensor(
            ["num_tokens", "num_heads", "head_dim_v"],
            dtype_from="q",
            description="In-place output buffer.",
        ),
        "out_lse": Tensor(
            ["num_tokens", "num_heads"],
            dtype="float32",
            description="In-place log-sum-exp (2-based; merges attn_sink when present).",
        ),
        "sm_scale": Scalar(
            "float32", description="Softmax scale, typically 1/sqrt(head_dim_qk)."
        ),
        "topk_length": Tensor(
            ["num_tokens"],
            dtype="int32",
            optional=True,
            description=(
                "Effective top-k length per query token. Required for sliding-window "
                "MLA near sequence start; None for uniform top-k."
            ),
        ),
        "attn_sink": Tensor(
            ["num_heads"],
            dtype="float32",
            optional=True,
            description=(
                "Per-head learnable bias added pre-softmax. FlashMLA V4 convention: "
                "output *= sigmoid(lse - sink) and lse' = log(exp(lse) + exp(sink))."
            ),
        ),
        "extra_kv_cache": Tensor(
            [
                "extra_num_pages",
                "extra_page_block_size",
                "1",
                "kv_bytes_per_token",
            ],
            dtype="uint8",
            optional=True,
            description=(
                "Optional secondary KV cache (DSv4 C4A / C128A dual-cache layers). "
                "When provided, extra_indices must also be passed. DSV4 only."
            ),
        ),
        "extra_indices": Tensor(
            ["num_tokens", "extra_topk"],
            dtype="int32",
            optional=True,
            description=(
                "Paged slot IDs for the secondary cache. -1 marks "
                "invalid / out-of-window slots."
            ),
        ),
        "extra_topk_length": Tensor(
            ["num_tokens"],
            dtype="int32",
            optional=True,
            description=(
                "Effective top-k length per query token for the secondary cache."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "num_heads", "head_dim_v"],
            dtype_from="q",
            description="Attention output (also mutated in place above).",
        ),
        "out_lse": Tensor(
            ["num_tokens", "num_heads"],
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits (sink-merged).",
        ),
    },
    constraints=[
        "indices.shape[0] == num_tokens",
        "indices.shape[-1] == topk",
        "kv_cache.shape[1] == page_block_size",
        "head_dim_qk in (512, 576)",
        "head_dim_v == 512",
        "extra_indices.shape[0] == num_tokens",
        "extra_indices.shape[-1] == extra_topk",
        "extra_kv_cache.shape[1] == extra_page_block_size",
    ],
    tags=[
        "status:wip",  # init + reference deferred to a follow-up; trace JSON
        # is still useful as a call-site descriptor.
        "sparse:topk",
        "backend:sm120",
        "model:dsv4_or_dsv32",
    ],
)


# ── Single prefill / single decode (non-batched) ──────────────────────────────


@torch.no_grad()
def _single_decode_reference(q, k, v, **kwargs):
    """Single-request decode: q @ K.T → softmax → @ V, broadcasting GQA."""
    num_qo_heads, head_dim = q.shape
    kv_len, num_kv_heads, _ = k.shape
    gqa_ratio = num_qo_heads // num_kv_heads
    sm_scale = kwargs.get("sm_scale")
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    output = torch.zeros_like(q, dtype=torch.float32)
    for h in range(num_qo_heads):
        kv_h = h // gqa_ratio
        logits = (
            torch.matmul(q[h].to(torch.float32), k[:, kv_h].to(torch.float32).T)
            * sm_scale
        )
        attn = torch.softmax(logits, dim=-1)
        output[h] = torch.matmul(attn, v[:, kv_h].to(torch.float32))
    return output.to(q.dtype)


@torch.no_grad()
def _single_prefill_reference(q, k, v, **kwargs):
    """Single-request prefill: SDPA with packed, boolean or causal masking."""
    qo_len, num_qo_heads, head_dim = q.shape
    kv_len, num_kv_heads, _ = k.shape
    gqa_ratio = num_qo_heads // num_kv_heads
    causal = bool(kwargs.get("causal", False))
    sm_scale = kwargs.get("sm_scale")
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    output = q.new_empty((qo_len, num_qo_heads, v.shape[-1]), dtype=torch.float32)
    mask = kwargs.get("custom_mask")
    packed = kwargs.get("packed_custom_mask")
    if packed is not None:
        # The API packs the entire row-major mask, without padding individual rows.
        shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
        bits = (packed[:, None] >> shifts) & 1
        mask = bits.flatten()[: qo_len * kv_len].view(qo_len, kv_len).bool()
    elif mask is None and causal:
        mask = torch.ones(qo_len, kv_len, dtype=torch.bool, device=q.device).tril(
            diagonal=kv_len - qo_len
        )
    for h in range(num_qo_heads):
        kv_h = h // gqa_ratio
        logits = (
            torch.matmul(q[:, h].to(torch.float32), k[:, kv_h].to(torch.float32).T)
            * sm_scale
        )
        if mask is not None:
            logits.masked_fill_(~mask, float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        if mask is not None:
            # A fully masked row has no probability mass.
            attn.masked_fill_(~mask, 0.0)
        output[:, h] = torch.matmul(attn, v[:, kv_h].to(torch.float32))
    return output.to(q.dtype)


def _single_decode_init(
    *,
    kv_len: int,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.single_decode_with_kv_cache``."""
    torch.manual_seed(seed)
    q = torch.randn(num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(kv_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    return {"q": q, "k": k, "v": v}


single_decode_with_kv_cache_trace = TraceTemplate(
    op_type="single_decode",
    name_prefix="single_decode",
    description=(
        "Single-request decode. Q has no batch dim "
        "([num_qo_heads, head_dim]); K and V are contiguous "
        "([kv_len, num_kv_heads, head_dim]). No paging, no plan()."
    ),
    axes={
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "kv_len": Var(description="Length of the K/V context."),
    },
    inputs={
        "q": Tensor(["num_qo_heads", "head_dim"]),
        "k": Tensor(
            ["kv_len", "num_kv_heads", "head_dim"],
            description="Key cache, shape varies with kv_layout (default NHD).",
        ),
        "v": Tensor(
            ["kv_len", "num_kv_heads", "head_dim"],
            description="Value cache, shape varies with kv_layout (default NHD).",
        ),
    },
    outputs={
        "output": Tensor(["num_qo_heads", "head_dim"], dtype_from="q"),
    },
    tags=["status:verified", "stage:decode"],
    reference=_single_decode_reference,
    check=_attention_check,
    init=_single_decode_init,
)


def _single_prefill_init(
    *,
    qo_len: int,
    kv_len: int = 256,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    head_dim_vo: int | None = None,
    kv_layout: str = "NHD",
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.single_prefill_with_kv_cache``."""
    torch.manual_seed(seed)
    q = torch.randn(qo_len, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(kv_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(
        kv_len, num_kv_heads, head_dim_vo or head_dim, dtype=q.dtype, device=device
    )
    inputs = {"q": q, "k": k, "v": v, "causal": True}
    if kv_layout == "HND":
        inputs["k"] = k.transpose(0, 1).contiguous()
        inputs["v"] = v.transpose(0, 1).contiguous()
        inputs["kv_layout"] = "HND"
    return inputs


def _single_prefill_hnd_init(
    *,
    qo_len: int,
    kv_len: int = 256,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    head_dim_vo: int | None = None,
    device: str = "cuda",
    seed: int = 0,
):
    return _single_prefill_init(
        qo_len=qo_len,
        kv_len=kv_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_dim_vo=head_dim_vo,
        kv_layout="HND",
        device=device,
        seed=seed,
    )


def _single_prefill_custom_mask_init(
    *,
    qo_len: int,
    kv_len: int = 256,
    packed_mask_len: int = 0,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    head_dim_vo: int | None = None,
    kv_layout: str = "NHD",
    device: str = "cuda",
    seed: int = 0,
):
    """Build a masked example with one visible key out of every two."""
    inputs = _single_prefill_init(
        qo_len=qo_len,
        kv_len=kv_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_dim_vo=head_dim_vo,
        kv_layout=kv_layout,
        device=device,
        seed=seed,
    )
    del inputs["causal"]
    device = inputs["q"].device
    if packed_mask_len and packed_mask_len == (qo_len * kv_len + 7) // 8:
        inputs["packed_custom_mask"] = torch.full(
            (packed_mask_len,), 0x55, dtype=torch.uint8, device=device
        )
    else:
        mask = torch.ones(qo_len, kv_len, dtype=torch.bool, device=device)
        mask.view(-1)[1::2] = False
        inputs["custom_mask"] = mask
    return inputs


def _single_prefill_custom_mask_hnd_init(
    *,
    qo_len: int,
    kv_len: int = 256,
    packed_mask_len: int = 0,
    num_qo_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    head_dim_vo: int | None = None,
    device: str = "cuda",
    seed: int = 0,
):
    """Build the same example with contiguous head-major K and V."""
    return _single_prefill_custom_mask_init(
        qo_len=qo_len,
        kv_len=kv_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_dim_vo=head_dim_vo,
        kv_layout="HND",
        device=device,
        seed=seed,
        packed_mask_len=packed_mask_len,
    )


def _single_prefill_hnd_reference(q, k, v, **kwargs):
    return _single_prefill_reference(q, k.transpose(0, 1), v.transpose(0, 1), **kwargs)


_single_prefill_hnd_reference._trace_reference_dependencies = (  # type: ignore[attr-defined]
    _single_prefill_reference,
)


for _init in (
    _single_prefill_init,
    _single_prefill_hnd_init,
    _single_prefill_custom_mask_init,
    _single_prefill_custom_mask_hnd_init,
):
    _init._trace_init_const_axes = (  # type: ignore[attr-defined]
        "num_qo_heads",
        "num_kv_heads",
        "head_dim",
        "head_dim_vo",
    )

_single_prefill_hnd_init._trace_init_dependencies = (_single_prefill_init,)  # type: ignore[attr-defined]
_single_prefill_custom_mask_init._trace_init_dependencies = (_single_prefill_init,)  # type: ignore[attr-defined]
_single_prefill_custom_mask_hnd_init._trace_init_dependencies = (  # type: ignore[attr-defined]
    _single_prefill_init,
    _single_prefill_custom_mask_init,
)


def _make_single_prefill_trace(*, masked, hnd, asymmetric):
    # Trace Apply looks up solutions by name. Keep the existing equal-width
    # NHD name and Q/K/V signature, and distinguish every other input contract.
    name = "single_prefill"
    axes = {
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "qo_len": Var(description="Length of the query sequence."),
        "kv_len": Var(description="Length of the K/V sequence."),
    }
    vo = "head_dim"
    if asymmetric:
        vo = "head_dim_vo"
        axes[vo] = Const(abbrev="dv")
    kv_axes = ["num_kv_heads", "kv_len"] if hnd else ["kv_len", "num_kv_heads"]
    inputs = {
        "q": Tensor(["qo_len", "num_qo_heads", "head_dim"]),
        "k": Tensor([*kv_axes, "head_dim"]),
        "v": Tensor([*kv_axes, vo]),
    }
    description = "Single-request prefill with " + ("HND" if hnd else "NHD") + " K/V."
    if masked:
        name += "_custom_mask"
        description += (
            " A flattened little-endian packed mask overrides the boolean mask."
            " Either overrides causal mode."
        )
        axes["packed_mask_len"] = Var(
            description="Byte length of the optional packed mask."
        )
        inputs["custom_mask"] = Tensor(
            ["qo_len", "kv_len"], dtype="bool", optional=True
        )
        inputs["packed_custom_mask"] = Tensor(
            ["packed_mask_len"], dtype="uint8", optional=True
        )
        init = (
            _single_prefill_custom_mask_hnd_init
            if hnd
            else _single_prefill_custom_mask_init
        )
    else:
        # Legacy equal-width NHD solutions accept exactly Q, K and V.
        if hnd or asymmetric:
            inputs["causal"] = Scalar("bool", optional=True)
        description += " Optional causal mask."
        init = _single_prefill_hnd_init if hnd else _single_prefill_init
    return TraceTemplate(
        op_type="single_prefill",
        name_prefix=name + ("_hnd" if hnd else "") + ("_asym" if asymmetric else ""),
        description=description,
        axes=axes,
        inputs=inputs,
        outputs={"output": Tensor(["qo_len", "num_qo_heads", vo], dtype_from="q")},
        tags=["status:verified", "stage:prefill"],
        reference=_single_prefill_hnd_reference if hnd else _single_prefill_reference,
        check=_attention_check,
        init=init,
    )


_SINGLE_PREFILL_TRACES = {
    (masked, hnd, asymmetric): _make_single_prefill_trace(
        masked=masked, hnd=hnd, asymmetric=asymmetric
    )
    for masked in (False, True)
    for hnd in (False, True)
    for asymmetric in (False, True)
}
single_prefill_with_kv_cache_trace = _SINGLE_PREFILL_TRACES[False, False, False]


def single_prefill_trace_dispatch(**kwargs):
    # Dense templates cannot carry NVFP4 or per-token FP8 scale factors.
    # For NVFP4, the stored V width also counts bytes rather than elements.
    if kwargs.get("kv_cache_sf") is not None:
        return None
    masked = (
        kwargs.get("custom_mask") is not None
        or kwargs.get("packed_custom_mask") is not None
    )
    q, v = kwargs.get("q"), kwargs.get("v")
    asymmetric = (
        isinstance(q, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and q.ndim == v.ndim == 3
        and q.shape[-1] != v.shape[-1]
    )
    return _SINGLE_PREFILL_TRACES[masked, kwargs.get("kv_layout") == "HND", asymmetric]


single_prefill_trace_dispatch.templates = list(_SINGLE_PREFILL_TRACES.values())  # type: ignore[attr-defined]


# ── TRTLLM paged attention ────────────────────────────────────────────────────
# kv_cache shape is [num_pages, 1 or 2, num_kv_heads, page_size, head_dim] in HND
# (or NHD equivalents). The "1 or 2" axis is 1 for single-tensor interleaved
# layout and 2 for [K, V] split; we model it as a separate dim "kv_cache_dim".

_TRTLLM_AXES: dict[str, Var | Const] = {
    "num_tokens": Var(description="Total query tokens across the batch."),
    "num_heads": Const(abbrev="h"),
    "num_kv_heads": Const(abbrev="kv"),
    "head_dim": Const(abbrev="d"),
    "page_size": Const(abbrev="ps"),
    "num_pages": Var(),
    "kv_cache_dim": Const(
        abbrev="",
        description="1 for interleaved (K,V) single tensor; 2 for separate K/V halves.",
    ),
    "batch_size": Var(),
}


@torch.no_grad()
def _trtllm_kv_from_cache(kv_cache, kv_cache_dim, num_heads, side):
    """Split a TRT-LLM paged kv_cache tensor into either K or V slice.

    kv_cache: [num_pages, kv_cache_dim, num_kv_heads, page_size, head_dim]
    kv_cache_dim == 1: K/V interleaved head-wise along num_kv_heads
    kv_cache_dim == 2: kv_cache[:, 0] is K, kv_cache[:, 1] is V
    """
    if kv_cache_dim == 2:
        return kv_cache[:, 0] if side == "k" else kv_cache[:, 1]
    # Interleaved along heads: even = K, odd = V.
    sel = 0 if side == "k" else 1
    return kv_cache[:, 0, sel::2]


@torch.no_grad()
def _trtllm_paged_attention_reference(
    query, kv_cache, block_tables, seq_lens, causal=False, **kwargs
):
    """Shared reference for trtllm_batch_{decode, context}.

    Treats query as [num_tokens, num_heads, head_dim]; expands each batch's
    variable-length query tokens against its paged KV slice and applies
    optional causal mask.

    ``kv_layout`` selects the per-page memory layout:
      * ``"HND"`` (default): ``[num_pages, kv_cache_dim, num_kv_heads, page_size, head_dim]``
      * ``"NHD"``           : ``[num_pages, kv_cache_dim, page_size, num_kv_heads, head_dim]``
    """
    kv_layout = kwargs.get("kv_layout", "HND")
    num_tokens, num_heads, head_dim = query.shape
    if kv_layout == "HND":
        num_pages, kv_cache_dim, num_kv_heads, page_size, _ = kv_cache.shape
    else:
        num_pages, kv_cache_dim, page_size, num_kv_heads, _ = kv_cache.shape
    gqa_ratio = num_heads // num_kv_heads
    bmm1_scale = float(kwargs.get("bmm1_scale", 1.0 / math.sqrt(head_dim)) or 1.0)
    bmm2_scale = float(kwargs.get("bmm2_scale", 1.0) or 1.0)
    cum_seq_lens_q = kwargs.get("cum_seq_lens_q")
    window_left_arg = kwargs.get("window_left")
    window_right_arg = kwargs.get("window_right")
    window_left = -1 if window_left_arg is None else int(window_left_arg)
    window_right = -1 if window_right_arg is None else int(window_right_arg)
    variable_window_token_starts = kwargs.get("variable_window_token_starts")
    variable_window_token_ends = kwargs.get("variable_window_token_ends")
    batch_size = block_tables.shape[0]
    output = torch.zeros_like(query, dtype=torch.float32)
    for b in range(batch_size):
        n_pages_used = (int(seq_lens[b].item()) + page_size - 1) // page_size
        pages = block_tables[b, :n_pages_used].to(torch.long)
        kv_len = int(seq_lens[b].item())
        k_b = _trtllm_kv_from_cache(kv_cache[pages], kv_cache_dim, num_heads, "k")
        v_b = _trtllm_kv_from_cache(kv_cache[pages], kv_cache_dim, num_heads, "v")
        if kv_layout == "HND":
            # [n_pages, Hk, PS, D] → [Hk, n_pages * PS, D] (per-head flatten).
            k_flat = k_b.transpose(1, 2).reshape(-1, num_kv_heads, head_dim)[:kv_len]
            v_flat = v_b.transpose(1, 2).reshape(-1, num_kv_heads, head_dim)[:kv_len]
        else:
            # NHD: [n_pages, PS, Hk, D] reshapes directly.
            k_flat = k_b.reshape(-1, num_kv_heads, head_dim)[:kv_len]
            v_flat = v_b.reshape(-1, num_kv_heads, head_dim)[:kv_len]
        # Figure out which query tokens belong to this batch.
        if cum_seq_lens_q is not None:
            q_start = int(cum_seq_lens_q[b].item())
            q_end = int(cum_seq_lens_q[b + 1].item())
        else:
            q_start = b * (num_tokens // batch_size)
            q_end = q_start + (num_tokens // batch_size)
        q_b = query[q_start:q_end].to(torch.float32)
        for h in range(num_heads):
            kv_h = h // gqa_ratio
            logits = (
                torch.matmul(q_b[:, h], k_flat[:, kv_h].to(torch.float32).T)
                * bmm1_scale
            )
            qi = q_end - q_start
            q_positions = torch.arange(qi, device=query.device) + max(0, kv_len - qi)
            k_positions = torch.arange(kv_len, device=query.device)
            if variable_window_token_starts is not None:
                visible = (
                    k_positions[None, :]
                    >= variable_window_token_starts[q_start:q_end, None]
                ) & (
                    k_positions[None, :]
                    <= variable_window_token_ends[q_start:q_end, None]
                )
            else:
                visible = torch.ones_like(logits, dtype=torch.bool)
                if causal:
                    visible &= k_positions[None, :] <= q_positions[:, None]
                if window_left >= 0:
                    visible &= k_positions[None, :] >= (
                        q_positions[:, None] - window_left
                    )
                if window_right >= 0 and not causal:
                    visible &= k_positions[None, :] <= (
                        q_positions[:, None] + window_right
                    )
            logits = logits.masked_fill(~visible, -float("inf"))
            attn = torch.softmax(logits, dim=-1)
            output[q_start:q_end, h] = (
                torch.matmul(attn, v_flat[:, kv_h].to(torch.float32)) * bmm2_scale
            )
    return output.to(query.dtype)


@torch.no_grad()
def _trtllm_batch_decode_reference(
    query, kv_cache, workspace_buffer, block_tables, seq_lens, max_seq_len, **kwargs
):
    return _trtllm_paged_attention_reference(
        query, kv_cache, block_tables, seq_lens, causal=False, **kwargs
    )


# Inlined into the dumped JSON so the rendered reference is runnable standalone.
_trtllm_batch_decode_reference._trace_reference_dependencies = (
    _trtllm_kv_from_cache,
    _trtllm_paged_attention_reference,
)


@torch.no_grad()
def _trtllm_batch_context_reference(
    query,
    kv_cache,
    workspace_buffer,
    block_tables,
    seq_lens,
    max_q_len,
    max_kv_len,
    bmm1_scale,
    bmm2_scale,
    batch_size,
    cum_seq_lens_q,
    cum_seq_lens_kv,
    **kwargs,
):
    reference_kwargs = dict(kwargs)
    causal = bool(reference_kwargs.pop("causal", True))
    return _trtllm_paged_attention_reference(
        query,
        kv_cache,
        block_tables,
        seq_lens,
        causal=causal,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        cum_seq_lens_q=cum_seq_lens_q,
        **reference_kwargs,
    )


# Inlined into the dumped JSON so the rendered reference is runnable standalone.
_trtllm_batch_context_reference._trace_reference_dependencies = (
    _trtllm_kv_from_cache,
    _trtllm_paged_attention_reference,
)


def _trtllm_batch_decode_init(
    *,
    num_tokens: int,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    page_size: int = 16,
    num_pages: int = 0,
    kv_cache_dim: int = 2,
    batch_size: int = 1,
    max_pages_per_seq: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``trtllm_batch_decode_with_kv_cache``."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_tokens % batch_size != 0:
        raise ValueError("num_tokens must be divisible by batch_size")
    torch.manual_seed(seed)
    q_len_per_req = num_tokens // batch_size
    max_pages_per_seq = max_pages_per_seq or max(
        1, (num_pages + batch_size - 1) // batch_size
    )
    num_pages = max(num_pages, batch_size * max_pages_per_seq)
    kv_len = page_size * max_pages_per_seq
    query = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    kv_cache = torch.randn(
        num_pages,
        kv_cache_dim,
        num_kv_heads,
        page_size,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    block_tables = torch.arange(
        batch_size * max_pages_per_seq, dtype=torch.int32, device=device
    ).reshape(batch_size, max_pages_per_seq)
    seq_lens = torch.full((batch_size,), kv_len, dtype=torch.int32, device=device)
    workspace_buffer = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    return {
        "query": query,
        "kv_cache": kv_cache,
        "workspace_buffer": workspace_buffer,
        "block_tables": block_tables,
        "seq_lens": seq_lens,
        "max_seq_len": int(kv_len),
        "bmm1_scale": 1.0 / math.sqrt(head_dim),
        "bmm2_scale": 1.0,
        "kv_layout": "HND",
        "q_len_per_req": int(q_len_per_req),
    }


def _trtllm_batch_context_init(
    *,
    num_tokens: int,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    page_size: int = 16,
    num_pages: int = 0,
    kv_cache_dim: int = 2,
    batch_size: int = 1,
    max_pages_per_seq: int = 0,
    batch_size_plus_1_q: int = 0,
    batch_size_plus_1_kv: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``trtllm_batch_context_with_kv_cache``."""
    del batch_size_plus_1_q, batch_size_plus_1_kv
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_tokens % batch_size != 0:
        raise ValueError("num_tokens must be divisible by batch_size")
    torch.manual_seed(seed)
    q_len = num_tokens // batch_size
    max_pages_per_seq = max_pages_per_seq or max(
        1, (num_pages + batch_size - 1) // batch_size
    )
    num_pages = max(num_pages, batch_size * max_pages_per_seq)
    kv_len = page_size * max_pages_per_seq
    query = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    kv_cache = torch.randn(
        num_pages,
        kv_cache_dim,
        num_kv_heads,
        page_size,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    block_tables = torch.arange(
        batch_size * max_pages_per_seq, dtype=torch.int32, device=device
    ).reshape(batch_size, max_pages_per_seq)
    seq_lens = torch.full((batch_size,), kv_len, dtype=torch.int32, device=device)
    cum_seq_lens_q = (
        torch.arange(batch_size + 1, dtype=torch.int32, device=device) * q_len
    )
    cum_seq_lens_kv = (
        torch.arange(batch_size + 1, dtype=torch.int32, device=device) * kv_len
    )
    workspace_buffer = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    return {
        "query": query,
        "kv_cache": kv_cache,
        "workspace_buffer": workspace_buffer,
        "block_tables": block_tables,
        "seq_lens": seq_lens,
        "max_q_len": int(q_len),
        "max_kv_len": int(kv_len),
        "bmm1_scale": 1.0 / math.sqrt(head_dim),
        "bmm2_scale": 1.0,
        "batch_size": int(batch_size),
        "cum_seq_lens_q": cum_seq_lens_q,
        "cum_seq_lens_kv": cum_seq_lens_kv,
        "kv_layout": "HND",
    }


trtllm_batch_decode_trace = TraceTemplate(
    op_type="trtllm_paged",
    name_prefix="trtllm_batch_decode",
    description=(
        "SM100+ TRT-LLM paged decode. Single interleaved kv_cache "
        "[num_pages, 1 or 2, Hkv, page_size, D], rectangular block_tables, "
        "two scales (bmm1_scale post-QK, bmm2_scale post-softmax·V) for "
        "FP8/FP4 numerics. Supports q_len_per_req > 1 for spec decoding."
    ),
    axes=_TRTLLM_AXES,
    inputs={
        "query": Tensor(["num_tokens", "num_heads", "head_dim"]),
        "kv_cache": Tensor(
            ["num_pages", "kv_cache_dim", "num_kv_heads", "page_size", "head_dim"],
            description="Paged KV cache; kv_cache_dim is 1 (interleaved) or 2 (K+V).",
        ),
        "block_tables": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
            description="Page table mapping per sequence.",
        ),
        "seq_lens": Tensor(
            ["batch_size"],
            dtype="int32",
            description="Actual KV sequence length per batch entry.",
        ),
        "request_order": Tensor(
            ["batch_size"],
            dtype="int32",
            optional=True,
            description="Graph-stable launch-slot to logical-request mapping.",
        ),
        "max_seq_len": Scalar(
            "int32", description="Maximum K/V sequence length in the batch."
        ),
        "bmm1_scale": Scalar(
            "float32", optional=True, description="Scale applied after Q @ K^T."
        ),
        "bmm2_scale": Scalar(
            "float32", optional=True, description="Scale applied after softmax @ V."
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="query"),
    },
    tags=["status:verified", "stage:decode", "backend:trtllm"],
    reference=_trtllm_batch_decode_reference,
    init=_trtllm_batch_decode_init,
)

# Add max_pages_per_seq axis used above
trtllm_batch_decode_trace.axes["max_pages_per_seq"] = Var(
    description="Maximum number of pages per sequence (block_tables width)."
)


_TRTLLM_DCP_INPUTS = {
    **trtllm_batch_decode_trace.inputs,
    "bmm2_scale": Scalar(
        "float32",
        optional=True,
        description="FP8 V/output scale; must be 1.0 for BF16 KV.",
    ),
    "causal_seqlens_kv_global": Tensor(
        ["batch_size"],
        dtype="int32",
        description=(
            "Committed global-prefix length before speculative row zero for "
            "each request."
        ),
    ),
    "cp_world": Scalar("int32", description="Decode-context-parallel world size."),
    "cp_rank": Scalar("int32", description="Round-robin DCP rank."),
    "q_len_per_req": Scalar(
        "int32", description="Uniform speculative query length per request."
    ),
}


trtllm_batch_decode_dcp_spec_trace = TraceTemplate(
    op_type="trtllm_paged_dcp_spec",
    name_prefix="trtllm_batch_decode_dcp_spec",
    description=(
        "SM100/SM103 BF16-Q paged GQA decode with round-robin DCP ownership "
        "and a row-dependent global causal bound for speculative queries. "
        "KV is either BF16/page16 or FP8 e4m3/page64. "
        "This form describes a combined K/V cache tensor. The operation "
        "writes caller-owned BF16 output and FP32 base-2 LSE buffers."
    ),
    axes=dict(trtllm_batch_decode_trace.axes),
    inputs=_TRTLLM_DCP_INPUTS,
    outputs={
        "output": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="query"),
        "lse": Tensor(["num_tokens", "num_heads"], dtype="float32"),
    },
    constraints=[
        "q_len_per_req in [1, 2, 3, 4, 5, 6, 8]",
        "cp_world in [1, 2, 4, 8]",
        "0 <= cp_rank < cp_world",
        "head_dim == 128",
        "page_size in [16, 64]",
        "q_len_per_req != 3 or page_size == 64",
    ],
    tags=["status:verified", "stage:decode", "backend:dcp-spec"],
)


trtllm_batch_decode_dcp_spec_split_kv_trace = TraceTemplate(
    op_type="trtllm_paged_dcp_spec",
    name_prefix="trtllm_batch_decode_dcp_spec_split_kv",
    description=(
        "SM100/SM103 BF16-Q paged GQA decode with round-robin DCP ownership "
        "and a row-dependent global causal bound for speculative queries. "
        "KV is either BF16/page16 or FP8 e4m3/page64. "
        "This form describes the public (K, V) cache tuple. The operation "
        "writes caller-owned BF16 output and FP32 base-2 LSE buffers."
    ),
    axes={
        "num_tokens": Var(description="Total query tokens across the batch."),
        "num_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="ps"),
        "num_pages": Var(),
        "batch_size": Var(),
        "max_pages_per_seq": Var(
            description="Maximum number of pages per sequence (block_tables width)."
        ),
    },
    inputs={
        "query": Tensor(["num_tokens", "num_heads", "head_dim"]),
        "k_cache": Tensor(
            ["num_pages", "num_kv_heads", "page_size", "head_dim"],
            param="kv_cache",
            tuple_idx=0,
            description="Compact rank-local paged key cache in HND layout.",
        ),
        "v_cache": Tensor(
            ["num_pages", "num_kv_heads", "page_size", "head_dim"],
            param="kv_cache",
            tuple_idx=1,
            description="Compact rank-local paged value cache in HND layout.",
        ),
        "block_tables": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
            description="Rank-local compact page table.",
        ),
        "seq_lens": Tensor(
            ["batch_size"],
            dtype="int32",
            description="Stored rank-local KV lengths.",
        ),
        "max_seq_len": Scalar(
            "int32", description="Maximum stored rank-local KV length."
        ),
        "bmm1_scale": Scalar(
            "float32", optional=True, description="Scale applied after Q @ K^T."
        ),
        "bmm2_scale": Scalar(
            "float32",
            optional=True,
            description="FP8 V/output scale; must be 1.0 for BF16 KV.",
        ),
        "causal_seqlens_kv_global": Tensor(
            ["batch_size"],
            dtype="int32",
            description=(
                "Committed global-prefix length before speculative row zero "
                "for each request."
            ),
        ),
        "cp_world": Scalar("int32", description="Decode-context-parallel world size."),
        "cp_rank": Scalar("int32", description="Round-robin DCP rank."),
        "q_len_per_req": Scalar(
            "int32", description="Uniform speculative query length per request."
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="query"),
        "lse": Tensor(["num_tokens", "num_heads"], dtype="float32"),
    },
    constraints=[
        "q_len_per_req in [1, 2, 3, 4, 5, 6, 8]",
        "cp_world in [1, 2, 4, 8]",
        "0 <= cp_rank < cp_world",
        "head_dim == 128",
        "page_size in [16, 64]",
        "q_len_per_req != 3 or page_size == 64",
    ],
    tags=["status:verified", "stage:decode", "backend:dcp-spec"],
)


@torch.no_grad()
def _trtllm_batch_decode_block_sparse_reference(
    query, kv_cache, workspace_buffer, block_tables, seq_lens, max_seq_len, **kwargs
):
    """Reference for block-sparse decode: per-KV-head page tables and seq lens.

    ``block_tables`` is ``[num_kv_heads, batch_size, max_pages_per_seq]`` with
    each row holding the selected pages packed at the front (ascending
    original order); ``seq_lens`` is ``[num_kv_heads, batch_size]`` with the
    per-head surviving KV token counts. For ``q_len_per_req > 1`` the causal
    mask applies over the compacted per-head sequence (query ``i`` attends to
    compacted positions ``j <= L - q_len_per_req + i``), which equals the true
    causal mask when the selected pages include the current-position block.
    """
    kv_layout = kwargs.get("kv_layout", "HND")
    num_tokens, num_heads, head_dim = query.shape
    if kv_layout == "HND":
        _, kv_cache_dim, num_kv_heads, page_size, _ = kv_cache.shape
    else:
        _, kv_cache_dim, page_size, num_kv_heads, _ = kv_cache.shape
    gqa_ratio = num_heads // num_kv_heads
    bmm1_scale = float(kwargs.get("bmm1_scale", 1.0 / math.sqrt(head_dim)) or 1.0)
    bmm2_scale = float(kwargs.get("bmm2_scale", 1.0) or 1.0)
    batch_size = block_tables.shape[1]
    q_len_per_req = int(kwargs.get("q_len_per_req") or (num_tokens // batch_size))
    output = torch.zeros_like(query, dtype=torch.float32)
    for b in range(batch_size):
        q_start = b * q_len_per_req
        q_end = q_start + q_len_per_req
        q_b = query[q_start:q_end].to(torch.float32)
        for kv_h in range(num_kv_heads):
            kv_len = int(seq_lens[kv_h, b].item())
            n_pages_used = (kv_len + page_size - 1) // page_size
            pages = block_tables[kv_h, b, :n_pages_used].to(torch.long)
            k_b = _trtllm_kv_from_cache(kv_cache[pages], kv_cache_dim, num_heads, "k")
            v_b = _trtllm_kv_from_cache(kv_cache[pages], kv_cache_dim, num_heads, "v")
            if kv_layout == "HND":
                k_flat = k_b[:, kv_h].reshape(-1, head_dim)[:kv_len].to(torch.float32)
                v_flat = v_b[:, kv_h].reshape(-1, head_dim)[:kv_len].to(torch.float32)
            else:
                k_flat = (
                    k_b[:, :, kv_h].reshape(-1, head_dim)[:kv_len].to(torch.float32)
                )
                v_flat = (
                    v_b[:, :, kv_h].reshape(-1, head_dim)[:kv_len].to(torch.float32)
                )
            for g in range(gqa_ratio):
                h = kv_h * gqa_ratio + g
                logits = torch.matmul(q_b[:, h], k_flat.T) * bmm1_scale
                if q_len_per_req > 1:
                    # Causal over the compacted per-head sequence tail.
                    mask = torch.full_like(logits, float("-inf"))
                    for i in range(q_len_per_req):
                        mask[i, : kv_len - q_len_per_req + 1 + i] = 0.0
                    logits = logits + mask
                attn = torch.softmax(logits, dim=-1)
                output[q_start:q_end, h] = torch.matmul(attn, v_flat) * bmm2_scale
    return output.to(query.dtype)


# Inlined into the dumped JSON so the rendered reference is runnable standalone.
_trtllm_batch_decode_block_sparse_reference._trace_reference_dependencies = (
    _trtllm_kv_from_cache,
)


def _trtllm_batch_decode_block_sparse_init(
    *,
    num_tokens: int,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    page_size: int = 16,
    num_pages: int = 0,
    kv_cache_dim: int = 2,
    batch_size: int = 1,
    max_pages_per_seq: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build block-sparse inputs for ``trtllm_batch_decode_with_kv_cache``."""
    base = _trtllm_batch_decode_init(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        num_pages=num_pages,
        kv_cache_dim=kv_cache_dim,
        batch_size=batch_size,
        max_pages_per_seq=max_pages_per_seq,
        device=device,
        seed=seed,
    )
    dense_tables = base["block_tables"]  # [batch_size, max_pages_per_seq]
    bsz, max_p = dense_tables.shape
    head_tables = torch.zeros(
        (num_kv_heads, bsz, max_p), dtype=torch.int32, device=device
    )
    sparse_lens = torch.zeros((num_kv_heads, bsz), dtype=torch.int32, device=device)
    # Give each KV head a different page subset: head h keeps the last
    # (max_p - h) pages — ascending order, always includes the tail page
    # holding the current query positions.
    for h in range(num_kv_heads):
        n_sel = max(1, max_p - h)
        head_tables[h, :, :n_sel] = dense_tables[:, max_p - n_sel :]
        sparse_lens[h, :] = n_sel * page_size
    base["block_tables"] = head_tables.contiguous()
    base["seq_lens"] = sparse_lens.contiguous()
    base["max_seq_len"] = int(sparse_lens.max().item())
    base["enable_block_sparse_attention"] = True
    return base


# Inlined into the dumped JSON so the rendered init is runnable standalone.
_trtllm_batch_decode_block_sparse_init._trace_init_dependencies = (  # type: ignore[attr-defined]
    _trtllm_batch_decode_init,
)


trtllm_batch_decode_block_sparse_trace = TraceTemplate(
    op_type="trtllm_paged",
    name_prefix="trtllm_batch_decode_block_sparse",
    description=(
        "SM100+ TRT-LLM paged decode with block-sparse attention: each KV "
        "head attends to its own subset of KV cache pages. block_tables and "
        "seq_lens gain a leading num_kv_heads dimension; selected pages are "
        "packed densely at the front of each row in ascending original order "
        "and seq_lens holds the per-head surviving KV token counts."
    ),
    axes=_TRTLLM_AXES,
    inputs={
        "query": Tensor(["num_tokens", "num_heads", "head_dim"]),
        "kv_cache": Tensor(
            ["num_pages", "kv_cache_dim", "num_kv_heads", "page_size", "head_dim"],
            description="Paged KV cache; kv_cache_dim is 1 (interleaved) or 2 (K+V).",
        ),
        "block_tables": Tensor(
            ["num_kv_heads", "batch_size", "max_pages_per_seq"],
            dtype="int32",
            description=(
                "Per-KV-head page tables; selected pages packed at the front "
                "of each row in ascending original order."
            ),
        ),
        "seq_lens": Tensor(
            ["num_kv_heads", "batch_size"],
            dtype="int32",
            description="Surviving KV token count per (kv head, sequence).",
        ),
        "max_seq_len": Scalar(
            "int32",
            description="Maximum surviving K/V length over all (kv head, sequence).",
        ),
        "bmm1_scale": Scalar(
            "float32", optional=True, description="Scale applied after Q @ K^T."
        ),
        "bmm2_scale": Scalar(
            "float32", optional=True, description="Scale applied after softmax @ V."
        ),
        "enable_block_sparse_attention": Scalar(
            "bool", description="Must be True for the block-sparse layout."
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="query"),
    },
    tags=["status:verified", "stage:decode", "backend:trtllm"],
    reference=_trtllm_batch_decode_block_sparse_reference,
    init=_trtllm_batch_decode_block_sparse_init,
)


@torch.no_grad()
def _trtllm_batch_decode_token_sparse_reference(
    query, kv_cache, workspace_buffer, block_tables, seq_lens, max_seq_len, **kwargs
):
    """Reference for token-sparse decode: each query token attends only to its
    own K and V slot lists.

    ``block_tables`` is ``[batch_size, 2, sparse_top_k]``: row ``b`` holds the
    K slots, then the V slots, of query token ``b``, and ``seq_lens[b]``
    leading slots of each list are valid. A slot is a one-token page of the
    one KV head.
    """
    if isinstance(kv_cache, (tuple, list)):
        k_cache, v_cache = kv_cache
    else:
        k_cache, v_cache = kv_cache.unbind(1)
    head_dim = query.shape[-1]
    keys = k_cache.reshape(k_cache.shape[0], head_dim).to(torch.float32)
    values = v_cache.reshape(v_cache.shape[0], head_dim).to(torch.float32)
    bmm1_scale = float(kwargs.get("bmm1_scale") or 1.0 / math.sqrt(head_dim))
    bmm2_scale = float(kwargs.get("bmm2_scale") or 1.0)
    top_k = block_tables.shape[-1]
    valid = torch.arange(top_k, device=query.device) < seq_lens[:, None].to(
        query.device
    )
    k_rows = keys[block_tables[:, 0].to(torch.long).clamp(min=0)]  # [batch, top_k, D]
    v_rows = values[block_tables[:, 1].to(torch.long).clamp(min=0)]
    logits = torch.einsum("bhd,bkd->bhk", query.to(torch.float32), k_rows) * bmm1_scale
    logits = logits.masked_fill(~valid[:, None], float("-inf"))
    output = torch.matmul(torch.softmax(logits, dim=-1), v_rows) * bmm2_scale
    return output.to(query.dtype)


def _trtllm_batch_decode_token_sparse_init(
    *,
    num_tokens: int,
    batch_size: int | None = None,
    num_heads: int = 16,
    head_dim: int = 256,
    sparse_top_k: int = 512,
    num_pages: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build token-sparse inputs for ``trtllm_batch_decode_with_kv_cache``.

    Each query token is a request over one-token pages of one KV head. Its K
    and V slot lists are distinct random slots; the first token uses all
    ``sparse_top_k`` of them and the others a random count.
    If provided, ``batch_size`` must equal ``num_tokens``.
    """
    if batch_size is not None and batch_size != num_tokens:
        raise ValueError("token-sparse decode requires batch_size == num_tokens")
    torch.manual_seed(seed)
    num_pages = max(num_pages, 4 * sparse_top_k)
    query = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    kv_cache = torch.randn(
        num_pages, 2, 1, 1, head_dim, dtype=torch.bfloat16, device=device
    )
    slots = torch.rand(num_tokens, num_pages, device=device).argsort(dim=-1)
    slots = slots[:, :sparse_top_k].to(torch.int32)
    seq_lens = torch.randint(
        1, sparse_top_k + 1, (num_tokens,), dtype=torch.int32, device=device
    )
    seq_lens[0] = sparse_top_k
    return {
        "query": query,
        "kv_cache": kv_cache,
        "workspace_buffer": torch.zeros(
            128 * 1024 * 1024, dtype=torch.uint8, device=device
        ),
        "block_tables": torch.stack((slots, slots), dim=1).contiguous(),
        "seq_lens": seq_lens,
        "max_seq_len": int(sparse_top_k),
        "bmm1_scale": 1.0 / math.sqrt(head_dim),
        "bmm2_scale": 1.0,
        "kv_layout": "HND",
        "sparse_top_k": int(sparse_top_k),
        "uses_shared_paged_kv_idx": False,
    }


trtllm_batch_decode_token_sparse_trace = TraceTemplate(
    op_type="trtllm_paged",
    name_prefix="trtllm_batch_decode_token_sparse",
    description=(
        "SM100/SM103 TRT-LLM token-sparse MQA decode: each query token is a "
        "request over one-token pages of one KV head, and attends only to its "
        "own K and V slot lists, such as the Top-K keys of an indexer. "
        "block_tables holds each token's K slots, then its V slots, and "
        "seq_lens the number of valid leading slots of each list."
    ),
    # Not the dense template's max_pages_per_seq, which it adds to _TRTLLM_AXES.
    axes={
        **{k: v for k, v in _TRTLLM_AXES.items() if k != "max_pages_per_seq"},
        "lists": Const(
            abbrev="", description="The K slots, then the V slots.", value=2
        ),
        "top_k": Const(abbrev="topk", description="Slots per list."),
    },
    inputs={
        "query": Tensor(["num_tokens", "num_heads", "head_dim"]),
        "kv_cache": Tensor(
            ["num_pages", "kv_cache_dim", "num_kv_heads", "page_size", "head_dim"],
            description="Paged KV cache of one-token pages and one KV head.",
        ),
        "block_tables": Tensor(
            ["batch_size", "lists", "top_k"],
            dtype="int32",
            description="Each query token's K slots, then its V slots.",
        ),
        "seq_lens": Tensor(
            ["batch_size"],
            dtype="int32",
            description="Valid leading slots of each token's lists.",
        ),
        "max_seq_len": Scalar("int32", description="Slots per list (top_k)."),
        "bmm1_scale": Scalar(
            "float32", optional=True, description="Scale applied after Q @ K^T."
        ),
        "bmm2_scale": Scalar(
            "float32", optional=True, description="Scale applied after softmax @ V."
        ),
        "sparse_top_k": Scalar(
            "int32", description="Slots per list; a nonzero value selects token-sparse."
        ),
        "uses_shared_paged_kv_idx": Scalar(
            "bool", description="Must be False: K and V have separate slot lists."
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="query"),
    },
    constraints=[
        "num_tokens == batch_size",
        "num_kv_heads == 1",
        "page_size == 1",
        "top_k % 4 == 0",
        "num_heads <= 128",
        "head_dim != 512",
    ],
    tags=["status:verified", "stage:decode", "backend:trtllm"],
    reference=_trtllm_batch_decode_token_sparse_reference,
    init=_trtllm_batch_decode_token_sparse_init,
)


def trtllm_batch_decode_trace_dispatch(save_dir=None, name=None, **kwargs):
    """Select the dense, block-sparse, token-sparse or DCP decode template at call time.

    Pass as ``trace=trtllm_batch_decode_trace_dispatch`` to ``@flashinfer_api``
    so calls are dumped with the schema matching their cache and causal
    metadata instead of corrupting the conventional dense definition.
    """
    if kwargs.get("causal_seqlens_kv_global") is not None:
        if isinstance(kwargs.get("kv_cache"), (tuple, list)):
            return trtllm_batch_decode_dcp_spec_split_kv_trace
        return trtllm_batch_decode_dcp_spec_trace
    if kwargs.get("sparse_top_k"):
        return trtllm_batch_decode_token_sparse_trace
    if kwargs.get("enable_block_sparse_attention"):
        return trtllm_batch_decode_block_sparse_trace
    return trtllm_batch_decode_trace


# Expose both templates so _attach_fi_trace auto-registers them for the
# template-consistency tests.
trtllm_batch_decode_trace_dispatch.templates = [  # type: ignore[attr-defined]
    trtllm_batch_decode_trace,
    trtllm_batch_decode_block_sparse_trace,
    trtllm_batch_decode_token_sparse_trace,
    trtllm_batch_decode_dcp_spec_trace,
    trtllm_batch_decode_dcp_spec_split_kv_trace,
]

trtllm_batch_context_trace = TraceTemplate(
    op_type="trtllm_paged",
    name_prefix="trtllm_batch_context",
    description=(
        "SM100+ TRT-LLM paged context/prefill. Prefill twin of "
        "trtllm_batch_decode: same interleaved kv_cache and block_tables, "
        "but adds cum_seq_lens_q/cum_seq_lens_kv for variable-length "
        "queries."
    ),
    axes={
        **_TRTLLM_AXES,
        "max_pages_per_seq": Var(
            description="Maximum number of pages per sequence (block_tables width)."
        ),
    },
    inputs={
        "query": Tensor(["num_tokens", "num_heads", "head_dim"]),
        "kv_cache": Tensor(
            ["num_pages", "kv_cache_dim", "num_kv_heads", "page_size", "head_dim"],
            description="Paged KV cache; kv_cache_dim is 1 or 2.",
        ),
        "block_tables": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
            description="Page table mapping per sequence.",
        ),
        "seq_lens": Tensor(
            ["batch_size"],
            dtype="int32",
            description="Actual KV sequence length per batch entry.",
        ),
        "max_q_len": Scalar(
            "int32", description="Maximum query sequence length in the batch."
        ),
        "max_kv_len": Scalar(
            "int32", description="Maximum K/V sequence length in the batch."
        ),
        "bmm1_scale": Scalar("float32", description="Scale applied after Q @ K^T."),
        "bmm2_scale": Scalar("float32", description="Scale applied after softmax @ V."),
        "batch_size_scalar": Scalar("int32", param="batch_size"),
        "cum_seq_lens_q": Tensor(
            ["batch_size_plus_1_q"],
            dtype="int32",
            description="Cumulative Q sequence lengths, shape batch_size + 1.",
        ),
        "cum_seq_lens_kv": Tensor(
            ["batch_size_plus_1_kv"],
            dtype="int32",
            description="Cumulative KV sequence lengths, shape batch_size + 1.",
        ),
        "window_left": Scalar(
            "int32", optional=True, description="Left sliding-window reach."
        ),
        "causal": Scalar(
            "bool", optional=True, description="Whether to apply causal masking."
        ),
        "window_right": Scalar(
            "int32", optional=True, description="Right sliding-window reach."
        ),
        "variable_window_token_starts": Tensor(
            ["num_tokens"],
            dtype="int32",
            optional=True,
            description="Inclusive K/V start for each packed query token.",
        ),
        "variable_window_token_ends": Tensor(
            ["num_tokens"],
            dtype="int32",
            optional=True,
            description="Inclusive K/V end for each packed query token.",
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="query"),
    },
    tags=["status:verified", "stage:prefill", "backend:trtllm"],
    reference=_trtllm_batch_context_reference,
    init=_trtllm_batch_context_init,
)
trtllm_batch_context_trace.axes["batch_size_plus_1_q"] = Var(
    description="batch_size + 1."
)
trtllm_batch_context_trace.axes["batch_size_plus_1_kv"] = Var(
    description="batch_size + 1."
)


# ── TRT-LLM batch decode MLA (DeepSeek-style) ────────────────────────────────


@torch.no_grad()
def _trtllm_batch_decode_mla_reference(
    query,
    kv_cache,
    workspace_buffer,
    qk_nope_head_dim,
    kv_lora_rank,
    qk_rope_head_dim,
    block_tables,
    seq_lens,
    max_seq_len,
    **kwargs,
):
    """Reference for trtllm_batch_decode_with_kv_cache_mla.

    Query is concatenated [Q_nope, Q_pe] along the head_dim axis; the KV
    cache is [ckv ‖ kpe]. Dense calls return the K_nope-projected
    attention as ``[batch, q_len, num_heads, kv_lora_rank]``; ragged
    calls return ``[num_tokens, num_heads, kv_lora_rank]``.

    This reference models only the attention output, not optional LSE output.
    ``return_lse_base`` is accepted in kwargs and does not affect it.
    """
    cum_seq_lens_q = kwargs.get("cum_seq_lens_q")
    if cum_seq_lens_q is None:
        batch_size, q_len, num_heads, head_dim_qk = query.shape
        output = torch.zeros(
            (batch_size, q_len, num_heads, kv_lora_rank),
            dtype=query.dtype,
            device=query.device,
        )
    else:
        batch_size = cum_seq_lens_q.numel() - 1
        num_heads, head_dim_qk = query.shape[1:]
        output = torch.zeros(
            (*query.shape[:-1], kv_lora_rank),
            dtype=query.dtype,
            device=query.device,
        )
    assert head_dim_qk == kv_lora_rank + qk_rope_head_dim
    bmm1_scale = kwargs.get("bmm1_scale", 1.0)
    bmm1_scale = (
        float(bmm1_scale) if not isinstance(bmm1_scale, torch.Tensor) else bmm1_scale
    )
    if isinstance(bmm1_scale, torch.Tensor):
        bmm1_scale = float(bmm1_scale.item())
    bmm2_scale = kwargs.get("bmm2_scale", 1.0)
    if isinstance(bmm2_scale, torch.Tensor):
        bmm2_scale = float(bmm2_scale.item())
    # Accept kv_cache with optional leading "num_kv_heads=1" dim
    if kv_cache.dim() == 4:
        kv_cache = kv_cache.squeeze(1)
    page_size = kv_cache.shape[1]
    for b in range(batch_size):
        kv_len = int(seq_lens[b].item())
        n_pages = (kv_len + page_size - 1) // page_size
        pages = block_tables[b, :n_pages].to(torch.long)
        flat = kv_cache[pages].reshape(-1, head_dim_qk)[:kv_len].to(torch.float32)
        # MLA split: first kv_lora_rank dims = ckv (K_nope), last qk_rope_head_dim dims = kpe
        Kn = flat[:, :kv_lora_rank]
        Kp = flat[:, kv_lora_rank:]
        if cum_seq_lens_q is None:
            q_start = 0
            q_end = q_len
            q_batch = query[b]
        else:
            q_start = int(cum_seq_lens_q[b].item())
            q_end = int(cum_seq_lens_q[b + 1].item())
            q_batch = query[q_start:q_end]
        for t in range(q_end - q_start):
            q = q_batch[t].to(torch.float32)  # [num_heads, head_dim_qk]
            Qn = q[:, :kv_lora_rank]  # [num_heads, kv_lora_rank]
            Qp = q[:, kv_lora_rank:]  # [num_heads, qk_rope_head_dim]
            logits = (Qn @ Kn.T + Qp @ Kp.T) * bmm1_scale
            attn = torch.softmax(logits, dim=-1)
            if cum_seq_lens_q is None:
                output[b, t] = (attn @ Kn * bmm2_scale).to(query.dtype)
            else:
                output[q_start + t] = (attn @ Kn * bmm2_scale).to(query.dtype)
    return output


@torch.no_grad()
def _trtllm_batch_decode_mla_sparse_reference(
    query,
    kv_cache,
    workspace_buffer,
    qk_nope_head_dim,
    kv_lora_rank,
    qk_rope_head_dim,
    block_tables,
    seq_lens,
    max_seq_len,
    sparse_mla_top_k,
    sparse_mla_top_k_lens=None,
    **kwargs,
):
    """Reference for sparse top-k token MLA decode.

    This reference models only the attention output, not optional LSE output.
    ``return_lse_base`` is accepted in kwargs and does not affect it.
    """
    del workspace_buffer, qk_nope_head_dim, max_seq_len, sparse_mla_top_k
    batch_size, q_len, num_heads, head_dim_qk = query.shape
    assert head_dim_qk == kv_lora_rank + qk_rope_head_dim
    bmm1_scale = kwargs.get("bmm1_scale", 1.0)
    if isinstance(bmm1_scale, torch.Tensor):
        bmm1_scale = float(bmm1_scale.item())
    bmm2_scale = kwargs.get("bmm2_scale", 1.0)
    if isinstance(bmm2_scale, torch.Tensor):
        bmm2_scale = float(bmm2_scale.item())
    if kv_cache.dim() == 4:
        kv_cache = kv_cache.squeeze(1)
    kv_flat = kv_cache.reshape(-1, head_dim_qk).to(torch.float32)
    topk_lengths = sparse_mla_top_k_lens
    if topk_lengths is not None:
        topk_lengths = topk_lengths.reshape(batch_size, q_len)
    elif qk_rope_head_dim == 64 and seq_lens is not None:
        # QK576 bounds selected slots by each query's causal KV length.
        positions = torch.arange(q_len, dtype=seq_lens.dtype, device=seq_lens.device)
        topk_lengths = (seq_lens[:, None] - q_len + positions + 1).clamp_min(0)
    output = torch.zeros(
        (batch_size, q_len, num_heads, kv_lora_rank),
        dtype=query.dtype,
        device=query.device,
    )
    for b in range(batch_size):
        for t in range(q_len):
            tokens = block_tables[b, t].to(torch.long)
            valid = (tokens >= 0) & (tokens < kv_flat.shape[0])
            if topk_lengths is not None:
                valid &= (
                    torch.arange(tokens.numel(), device=query.device)
                    < topk_lengths[b, t]
                )
            tokens = tokens[valid]
            if tokens.numel() == 0:
                continue
            flat = kv_flat[tokens]
            kn = flat[:, :kv_lora_rank]
            kp = flat[:, kv_lora_rank:]
            q = query[b, t].to(torch.float32)
            qn = q[:, :kv_lora_rank]
            qp = q[:, kv_lora_rank:]
            logits = (qn @ kn.T + qp @ kp.T) * bmm1_scale
            attn = torch.softmax(logits, dim=-1)
            output[b, t] = (attn @ kn * bmm2_scale).to(query.dtype)
    return output


def _trtllm_batch_decode_mla_init(
    *,
    batch_size: int,
    q_len_per_request: int,
    num_heads: int = 128,
    head_dim_qk: int = 576,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    qk_nope_head_dim: int = 512,
    num_pages: int = 0,
    kv_pad_dim: int = 1,
    page_size: int = 64,
    max_pages_per_seq: int = 0,
    workspace_size: int = 256 << 20,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``trtllm_batch_decode_with_kv_cache_mla``."""
    torch.manual_seed(seed)
    max_pages_per_seq = max_pages_per_seq or max(
        1, (num_pages + batch_size - 1) // batch_size
    )
    num_pages = max(num_pages, batch_size * max_pages_per_seq)
    seq_len = page_size * max_pages_per_seq
    query = (
        torch.randn(
            batch_size,
            q_len_per_request,
            num_heads,
            head_dim_qk,
            dtype=torch.float32,
            device=device,
        )
        / 4.0
    ).to(torch.float8_e4m3fn)
    kv_cache = (
        torch.randn(
            num_pages,
            kv_pad_dim,
            page_size,
            head_dim_qk,
            dtype=torch.float32,
            device=device,
        )
        / 4.0
    ).to(torch.float8_e4m3fn)
    block_tables = torch.arange(
        batch_size * max_pages_per_seq, dtype=torch.int32, device=device
    ).reshape(batch_size, max_pages_per_seq)
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    workspace_buffer = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    return {
        "query": query,
        "kv_cache": kv_cache,
        "workspace_buffer": workspace_buffer,
        "qk_nope_head_dim": int(qk_nope_head_dim),
        "kv_lora_rank": int(kv_lora_rank),
        "qk_rope_head_dim": int(qk_rope_head_dim),
        "block_tables": block_tables,
        "seq_lens": seq_lens,
        "max_seq_len": int(seq_len),
        "bmm1_scale": 1.0 / math.sqrt(head_dim_qk),
        "bmm2_scale": 1.0,
        "is_var_seq": False,
    }


def _trtllm_batch_decode_mla_sparse_init(
    *,
    batch_size: int,
    q_len_per_request: int,
    num_query_rows: int | None = None,
    num_heads: int = 128,
    head_dim_qk: int = 576,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    qk_nope_head_dim: int = 512,
    num_pages: int,
    kv_pad_dim: int = 1,
    page_size: int = 64,
    sparse_mla_top_k: int = 2048,
    workspace_size: int = 256 << 20,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
):
    """Build inputs for sparse top-k ``trtllm_batch_decode_with_kv_cache_mla``."""
    if num_query_rows is not None and num_query_rows != batch_size * q_len_per_request:
        raise ValueError("num_query_rows must equal batch_size * q_len_per_request")
    torch.manual_seed(seed)
    num_pages = max(num_pages, 1)
    query = (
        torch.randn(
            batch_size,
            q_len_per_request,
            num_heads,
            head_dim_qk,
            dtype=torch.float32,
            device=device,
        )
        / 4.0
    ).to(dtype)
    kv_cache = (
        torch.randn(
            num_pages,
            kv_pad_dim,
            page_size,
            head_dim_qk,
            dtype=torch.float32,
            device=device,
        )
        / 4.0
    ).to(dtype)
    token_ids = torch.arange(sparse_mla_top_k, dtype=torch.int32, device=device) % (
        num_pages * page_size
    )
    block_tables = (
        token_ids.view(1, 1, sparse_mla_top_k)
        .expand(batch_size, q_len_per_request, sparse_mla_top_k)
        .contiguous()
    )
    seq_len = page_size * min(num_pages, sparse_mla_top_k)
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    workspace_buffer = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    inputs = {
        "query": query,
        "kv_cache": kv_cache,
        "workspace_buffer": workspace_buffer,
        "qk_nope_head_dim": int(qk_nope_head_dim),
        "kv_lora_rank": int(kv_lora_rank),
        "qk_rope_head_dim": int(qk_rope_head_dim),
        "block_tables": block_tables,
        "seq_lens": seq_lens,
        "max_seq_len": int(seq_len),
        "sparse_mla_top_k": int(sparse_mla_top_k),
        "bmm1_scale": 1.0 / math.sqrt(head_dim_qk),
        "bmm2_scale": 1.0,
        "is_var_seq": False,
    }
    if num_query_rows is not None:
        lengths = torch.full(
            (num_query_rows,),
            sparse_mla_top_k,
            dtype=torch.int32,
            device=device,
        )
        lengths[1::2] = sparse_mla_top_k // 2
        inputs["sparse_mla_top_k_lens"] = lengths
        # Only cuDNN accepts explicit lengths at QK576. Auto skips it below
        # the 128-row crossover in flashinfer.mla._cudnn_sparse.
        if head_dim_qk == 576 and num_query_rows < 128:
            inputs["backend"] = "cudnn"
    return inputs


_trtllm_batch_decode_mla_sparse_init._trace_init_const_axes = (  # type: ignore[attr-defined]
    "num_heads",
    "head_dim_qk",
    "kv_lora_rank",
    "qk_rope_head_dim",
    "qk_nope_head_dim",
    "kv_pad_dim",
    "page_size",
    "sparse_mla_top_k",
)


def _trtllm_batch_decode_mla_ragged_init(
    *,
    batch_size: int,
    num_tokens: int,
    batch_size_plus_1: int,
    num_heads: int = 128,
    head_dim_qk: int = 576,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    qk_nope_head_dim: int = 512,
    num_pages: int = 0,
    kv_pad_dim: int = 1,
    page_size: int = 64,
    max_pages_per_seq: int = 0,
    workspace_size: int = 256 << 20,
    device: str = "cuda",
    seed: int = 0,
):
    if batch_size_plus_1 != batch_size + 1:
        raise ValueError("batch_size_plus_1 must equal batch_size + 1")
    if num_tokens < batch_size:
        raise ValueError(
            "num_tokens must be at least batch_size for non-empty init segments"
        )

    base_q_len = num_tokens // batch_size
    extra = num_tokens % batch_size
    q_lens = torch.full((batch_size,), base_q_len, device=device, dtype=torch.int32)
    if extra:
        q_lens[:extra] += 1
    max_q_len = int(q_lens.max().item())

    dense = _trtllm_batch_decode_mla_init(
        batch_size=batch_size,
        q_len_per_request=max_q_len,
        num_heads=num_heads,
        head_dim_qk=head_dim_qk,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        num_pages=num_pages,
        kv_pad_dim=kv_pad_dim,
        page_size=page_size,
        max_pages_per_seq=max_pages_per_seq,
        workspace_size=workspace_size,
        device=device,
        seed=seed,
    )
    query = dense["query"]
    cum_seq_lens_q = torch.empty(
        batch_size_plus_1, device=query.device, dtype=torch.int32
    )
    cum_seq_lens_q[0] = 0
    cum_seq_lens_q[1:] = torch.cumsum(q_lens, dim=0)
    dense["query"] = torch.cat(
        [query[i, : int(q_lens[i].item())] for i in range(batch_size)],
        dim=0,
    )
    dense["cum_seq_lens_q"] = cum_seq_lens_q
    dense["max_q_len"] = max_q_len
    return dense


trtllm_batch_decode_mla_dense_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="trtllm_batch_decode_mla_dense",
    description=(
        "SM100+ TRT-LLM MLA paged decode. Query is concatenated [Q_nope, "
        "Q_pe] with head_dim_qk = kv_lora_rank + qk_rope_head_dim; KV cache "
        "is [ckv ‖ kpe]. Dense API calls pass "
        "[batch_size, q_len_per_request, num_heads, head_dim_qk] and return "
        "[batch_size, q_len_per_request, num_heads, kv_lora_rank]. "
        "The trace and reference currently model only the attention output, "
        "not the optional LSE output."
    ),
    axes={
        "batch_size": Var(),
        "q_len_per_request": Var(description="Query length per request (MTP depth)."),
        "num_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "kv_lora_rank": Const(abbrev="ckv"),
        "qk_rope_head_dim": Const(abbrev="kpe"),
        "qk_nope_head_dim": Const(abbrev="nope"),
        "num_pages": Var(),
        "kv_pad_dim": Const(
            abbrev="",
            description="Always 1; backwards-compat singleton dim in the rank-4 kv_cache layout.",
        ),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(),
        "workspace_size": Var(description="Workspace buffer length in bytes."),
    },
    inputs={
        "query": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "head_dim_qk"],
            description="Concatenated [Q_nope, Q_pe] dense query.",
        ),
        "kv_cache": Tensor(
            ["num_pages", "kv_pad_dim", "page_size", "head_dim_qk"],
            description=(
                "Paged KV cache [ckv ‖ kpe]. The kernel accepts both the 3D "
                "[num_pages, page_size, head_dim_qk] layout and the rank-4 "
                "[num_pages, 1, page_size, head_dim_qk] layout for backwards "
                "compatibility; this template models the rank-4 form."
            ),
        ),
        "workspace_buffer": Tensor(
            ["workspace_size"],
            dtype="uint8",
            description="Workspace scratch (flat byte buffer).",
        ),
        "qk_nope_head_dim": Scalar("int32"),
        "kv_lora_rank": Scalar("int32"),
        "qk_rope_head_dim": Scalar("int32"),
        "block_tables": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
            description="Page table mapping per sequence.",
        ),
        "seq_lens": Tensor(["batch_size"], dtype="int32"),
        "max_seq_len": Scalar("int32"),
        "bmm1_scale": Scalar(
            "float32",
            optional=True,
            description="Fused scale applied after Q @ K^T (includes 1/sqrt(head_dim_qk)).",
        ),
        "bmm2_scale": Scalar(
            "float32",
            optional=True,
            description="Scale applied after softmax @ V.",
        ),
        "return_lse_base": Scalar(
            "string",
            optional=True,
            description=(
                "LSE base: 'basee' selects base-e, 'base2' selects base-2, and None "
                "preserves the backend's historical default. "
                "Does not affect attention output."
            ),
        ),
        "skip_softmax_threshold_scale_factor": Scalar(
            "float32",
            optional=True,
            description="Threshold for skip-softmax sparsity (None disables).",
        ),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "kv_lora_rank"],
            dtype_from="query",
            description="Dense MLA output.",
        ),
    },
    tags=["status:verified", "stage:decode", "backend:trtllm", "mla"],
    reference=_trtllm_batch_decode_mla_reference,
    init=_trtllm_batch_decode_mla_init,
)


trtllm_batch_decode_mla_ragged_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="trtllm_batch_decode_mla_ragged",
    description=(
        "SM100+ TRT-LLM MLA paged decode for variable query lengths. Query is "
        "concatenated [Q_nope, Q_pe] in flattened "
        "[num_tokens, num_heads, head_dim_qk] form with cum_seq_lens_q. Output "
        "dim equals kv_lora_rank. The trace and reference currently model "
        "only the attention output, not the optional LSE output."
    ),
    axes={
        "batch_size": Var(),
        "num_tokens": Var(description="Total query tokens for variable query lengths."),
        "batch_size_plus_1": Var(description="batch_size + 1 for cum_seq_lens_q."),
        "num_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "kv_lora_rank": Const(abbrev="ckv"),
        "qk_rope_head_dim": Const(abbrev="kpe"),
        "qk_nope_head_dim": Const(abbrev="nope"),
        "num_pages": Var(),
        "kv_pad_dim": Const(
            abbrev="",
            description="Always 1; backwards-compat singleton dim in the rank-4 kv_cache layout.",
        ),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(),
        "workspace_size": Var(description="Workspace buffer length in bytes."),
    },
    inputs={
        "query": Tensor(
            ["num_tokens", "num_heads", "head_dim_qk"],
            description="Concatenated [Q_nope, Q_pe] flattened ragged query.",
        ),
        "kv_cache": Tensor(
            ["num_pages", "kv_pad_dim", "page_size", "head_dim_qk"],
            description=(
                "Paged KV cache [ckv ‖ kpe]. The kernel accepts both the 3D "
                "[num_pages, page_size, head_dim_qk] layout and the rank-4 "
                "[num_pages, 1, page_size, head_dim_qk] layout for backwards "
                "compatibility; this template models the rank-4 form."
            ),
        ),
        "workspace_buffer": Tensor(
            ["workspace_size"],
            dtype="uint8",
            description="Workspace scratch (flat byte buffer).",
        ),
        "qk_nope_head_dim": Scalar("int32"),
        "kv_lora_rank": Scalar("int32"),
        "qk_rope_head_dim": Scalar("int32"),
        "block_tables": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
            description="Page table mapping per sequence.",
        ),
        "seq_lens": Tensor(["batch_size"], dtype="int32"),
        "max_seq_len": Scalar("int32"),
        "bmm1_scale": Scalar(
            "float32",
            optional=True,
            description="Fused scale applied after Q @ K^T (includes 1/sqrt(head_dim_qk)).",
        ),
        "bmm2_scale": Scalar(
            "float32",
            optional=True,
            description="Scale applied after softmax @ V.",
        ),
        "cum_seq_lens_q": Tensor(
            ["batch_size_plus_1"],
            dtype="int32",
            description="Cumulative query sequence lengths for variable query lengths.",
        ),
        "max_q_len": Scalar(
            "int32",
            optional=True,
            description="Maximum query sequence length when cum_seq_lens_q is provided.",
        ),
        "return_lse_base": Scalar(
            "string",
            optional=True,
            description=(
                "LSE base: 'basee' selects base-e, 'base2' selects base-2, and None "
                "preserves the backend's historical default. "
                "Does not affect attention output."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["num_tokens", "num_heads", "kv_lora_rank"],
            dtype_from="query",
            description="Flattened ragged MLA output.",
        ),
    },
    tags=["status:verified", "stage:decode", "backend:trtllm", "mla"],
    reference=_trtllm_batch_decode_mla_reference,
    init=_trtllm_batch_decode_mla_ragged_init,
)


trtllm_batch_decode_mla_sparse_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="trtllm_batch_decode_mla_sparse",
    description=(
        "Sparse MLA paged attention (TRTLLM-GEN or eligible cuDNN DSA) with top-k token "
        "selection (DSV3.2 / GLM-5). Selected when sparse_mla_top_k > 0. "
        "block_tables contains physical token indices of shape [num_seqs, "
        "q_len_per_request, sparse_mla_top_k] rather than the dense "
        "[batch_size, max_pages_per_seq] layout. The trace and reference "
        "currently model only the attention output, not the optional LSE output."
    ),
    axes={
        "batch_size": Var(),
        "q_len_per_request": Var(description="Query length per request (MTP depth)."),
        "num_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "kv_lora_rank": Const(abbrev="ckv"),
        "qk_rope_head_dim": Const(abbrev="kpe"),
        "qk_nope_head_dim": Const(abbrev="nope"),
        "num_pages": Var(),
        "kv_pad_dim": Const(
            abbrev="",
            description="Always 1; backwards-compat singleton dim in the rank-4 kv_cache layout.",
        ),
        "page_size": Const(abbrev="ps"),
        "sparse_mla_top_k": Const(
            abbrev="topk",
            description="Number of top-k token slots selected per query token.",
        ),
        "workspace_size": Var(description="Workspace buffer length in bytes."),
    },
    inputs={
        "query": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "head_dim_qk"],
            description="Concatenated [Q_nope, Q_pe] query.",
        ),
        "kv_cache": Tensor(
            ["num_pages", "kv_pad_dim", "page_size", "head_dim_qk"],
            description="Paged KV cache [ckv ‖ kpe], rank-4 layout.",
        ),
        "workspace_buffer": Tensor(
            ["workspace_size"],
            dtype="uint8",
            description="Workspace scratch (flat byte buffer).",
        ),
        "qk_nope_head_dim": Scalar("int32"),
        "kv_lora_rank": Scalar("int32"),
        "qk_rope_head_dim": Scalar("int32"),
        "block_tables": Tensor(
            ["batch_size", "q_len_per_request", "sparse_mla_top_k"],
            dtype="int32",
            description=(
                "Sparse top-k token index: for each (sequence, query token), "
                "physical rows of the flattened KV pool selected by the indexer."
            ),
        ),
        "seq_lens": Tensor(["batch_size"], dtype="int32"),
        "max_seq_len": Scalar("int32"),
        "sparse_mla_top_k": Scalar(
            "int32",
            description="Number of top-k token slots selected per query token; >0 selects this template.",
        ),
        "bmm1_scale": Scalar(
            "float32",
            optional=True,
            description="Fused scale applied after Q @ K^T (includes 1/sqrt(head_dim_qk)).",
        ),
        "bmm2_scale": Scalar(
            "float32",
            optional=True,
            description="Scale applied after softmax @ V.",
        ),
        "skip_softmax_threshold_scale_factor": Scalar(
            "float32",
            optional=True,
            description=(
                "Threshold for skip-softmax sparsity (kernel rejects this "
                "kwarg when sparse_mla_top_k>0; documented for completeness)."
            ),
        ),
        "return_lse_base": Scalar(
            "string",
            optional=True,
            description=(
                "LSE base: 'basee' selects base-e, 'base2' selects base-2, and None "
                "preserves the backend's historical default. "
                "Does not affect attention output."
            ),
        ),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "kv_lora_rank"],
            dtype_from="query",
        ),
    },
    tags=[
        "status:verified",
        "stage:decode",
        "backend:trtllm",
        "backend:cudnn",
        "mla",
        "sparse",
    ],
    reference=_trtllm_batch_decode_mla_sparse_reference,
    init=_trtllm_batch_decode_mla_sparse_init,
)


# Trace Apply uses the definition name and ordered inputs to call positional
# solutions. Give explicit lengths a separate definition to preserve that ABI.
trtllm_batch_decode_mla_sparse_with_lengths_trace = TraceTemplate(
    op_type=trtllm_batch_decode_mla_sparse_trace.op_type,
    name_prefix="trtllm_batch_decode_mla_sparse_with_lengths",
    description=trtllm_batch_decode_mla_sparse_trace.description,
    axes={
        **trtllm_batch_decode_mla_sparse_trace.axes,
        "num_query_rows": Var(description="Total fixed-layout query rows."),
    },
    inputs={
        **trtllm_batch_decode_mla_sparse_trace.inputs,
        "sparse_mla_top_k_lens": Tensor(
            ["num_query_rows"],
            dtype="int32",
            optional=True,
            description=(
                "Active selected slots per query row, flattened in batch-major "
                "order. Overrides the QK576 causal prefix derived from seq_lens."
            ),
        ),
    },
    outputs=trtllm_batch_decode_mla_sparse_trace.outputs,
    tags=trtllm_batch_decode_mla_sparse_trace.tags,
    constraints=["num_query_rows == batch_size * q_len_per_request"],
    reference=_trtllm_batch_decode_mla_sparse_reference,
    init=_trtllm_batch_decode_mla_sparse_init,
)


def trtllm_batch_decode_mla_trace_dispatch(**kwargs):
    if kwargs.get("enable_dcp", False):
        raise NotImplementedError(
            "fi_trace does not yet represent cyclic DCP KV ownership or "
            "cross-rank LSE merging for MLA decode"
        )
    if kwargs.get("batch_invariant", False):
        return None
    sparse_mla_top_k = int(kwargs.get("sparse_mla_top_k", 0) or 0)
    if sparse_mla_top_k > 0:
        if kwargs.get("sparse_mla_top_k_lens") is not None:
            return trtllm_batch_decode_mla_sparse_with_lengths_trace
        return trtllm_batch_decode_mla_sparse_trace
    if kwargs.get("cum_seq_lens_q") is None:
        return trtllm_batch_decode_mla_dense_trace
    return trtllm_batch_decode_mla_ragged_trace


trtllm_batch_decode_mla_trace_dispatch.templates = [  # type: ignore[attr-defined]
    trtllm_batch_decode_mla_dense_trace,
    trtllm_batch_decode_mla_ragged_trace,
    trtllm_batch_decode_mla_sparse_trace,
    trtllm_batch_decode_mla_sparse_with_lengths_trace,
]


# ── DeepSeek-V4 sparse MLA decode ─────────────────────────────────────────────

# Page-layout dim order of a KV pool, keyed by the trace's cache form. HND and
# NHD keep the singleton KV-head dim; the 3-D form is the HND pool without it.
_DSV4_KV_CACHE_DIMS = {
    "hnd": ("num_pages", "kv_pad_dim", "page_size", "kv_dim"),
    "nhd": ("num_pages", "page_size", "kv_pad_dim", "kv_dim"),
    "3d": ("num_pages", "page_size", "kv_dim"),
}


def _dsv4_kv_cache_shape(kv_form: str, pool: str):
    return [
        name if name == "kv_pad_dim" else f"{pool}_{name}"
        for name in _DSV4_KV_CACHE_DIMS[kv_form]
    ]


def _dsv4_optional_dim(param: str, dim: int):
    def extract(kwargs):
        tensor = kwargs.get(param)
        if not isinstance(tensor, torch.Tensor) or dim >= tensor.ndim:
            return None
        return int(tensor.shape[dim])

    return extract


def _dsv4_inline_scales(kwargs):
    return 1 if "inline" in str(kwargs.get("kv_cache_format") or "") else None


def _dsv4_kv_cache_axes(kv_form: str, pool: str, *, extract: bool):
    dims = _DSV4_KV_CACHE_DIMS[kv_form]
    param = f"{pool}_kv_cache"
    abbrev = {"swa": "swa", "compressed": "c"}[pool]

    def const(name: str, suffix: str, description: str) -> Const:
        if extract:
            return Const(
                abbrev=abbrev + suffix,
                description=description,
                extract=_dsv4_optional_dim(param, dims.index(name)),
            )
        return Const(abbrev=abbrev + suffix, description=description)

    return {
        f"{pool}_num_pages": Var(description=f"Pages in {param}."),
        f"{pool}_page_size": const("page_size", "ps", f"Token rows per {pool} page."),
        f"{pool}_kv_dim": const(
            "kv_dim",
            "kvd",
            (
                f"Last dim of {param}: 512 for TRTLLM-GEN / HCA / SM100 CAKE "
                "FP8 or BF16 pools; packed bytes per token for SM120 pools "
                "(584 FP8, 528 FP8 DSv4.1, 384 NVFP4, 288 V41_FP4)."
            ),
        ),
    }


def _dsv4_kv_cache_input(kv_form: str, pool: str, *, optional: bool) -> Tensor:
    layout = {"hnd": "HND", "nhd": "NHD", "3d": "3-D HND"}[kv_form]
    return Tensor(
        _dsv4_kv_cache_shape(kv_form, pool),
        optional=optional,
        description=(
            f"{'SWA' if pool == 'swa' else 'Compressed'} KV pool in {layout} "
            "page layout; dtype follows kv_cache_format."
        ),
    )


_TraceIO = Dict[str, Union[Tensor, Scalar]]


def _dsv4_query_io(ragged: bool):
    inputs: _TraceIO
    if ragged:
        query_dims = ["num_tokens", "num_heads", "head_dim"]
        output_dims = ["num_tokens", "num_heads", "head_dim_v"]
        axes = {
            "batch_size": Var(),
            "batch_size_plus_1": Var(description="batch_size + 1."),
            "num_tokens": Var(description="Total query tokens (sum_q)."),
        }
        inputs = {
            "cum_seq_lens_q": Tensor(
                ["batch_size_plus_1"],
                dtype="int32",
                description="Cumulative query lengths of the varlen batch.",
            ),
            "max_q_len": Scalar(
                "int32",
                optional=True,
                description="Maximum per-request query length.",
            ),
        }
        rows = "num_tokens"
    else:
        query_dims = ["batch_size", "q_len_per_request", "num_heads", "head_dim"]
        output_dims = ["batch_size", "q_len_per_request", "num_heads", "head_dim_v"]
        axes = {
            "batch_size": Var(),
            "q_len_per_request": Var(description="Query length per request."),
        }
        inputs = {}
        rows = "batch_size * q_len_per_request"
    return query_dims, output_dims, axes, inputs, rows


_DSV4_HEAD_AXES = {
    "num_heads": Const(abbrev="h"),
    "head_dim": Const(abbrev="", description="Query head dim; always 512."),
    "head_dim_v": Const(abbrev="", value=512),
    "kv_pad_dim": Const(abbrev="", value=1),
}

_DSV4_SCALE_INPUTS: _TraceIO = {
    "bmm1_scale": Scalar(
        "float32",
        optional=True,
        description="Fused QK and softmax scale (Python float or FP32 tensor).",
    ),
    "bmm2_scale": Scalar(
        "float32",
        optional=True,
        description="Fused VO scale (Python float or FP32 tensor).",
    ),
    "sinks": Tensor(
        ["num_heads"],
        dtype="float32",
        optional=True,
        description="Per-head attention sink logits.",
    ),
    "kv_layout": Scalar("string", optional=True, description="'HND' or 'NHD'."),
}

_DSV4_TAGS = ["status:wip", "stage:decode", "mla", "sparse:topk", "model:dsv4"]


def _dsv4_sparse_mla_metadata_inputs(*, rope_quant: bool) -> _TraceIO:
    inputs: _TraceIO = {
        "sparse_indices": Tensor(
            ["num_index_rows", "sparse_topk"],
            dtype="int32",
            description=(
                "TRTLLM-GEN / CAKE combined table (first 128 columns SWA rows, "
                "then compressed rows) or the SWA segment of the SM120 table. "
                "-1 marks an unused slot."
            ),
        ),
        "sparse_topk_lens": Tensor(
            ["num_index_rows"],
            dtype="int32",
            optional=not rope_quant,
            description="Active combined length per row, including 128 SWA slots.",
        ),
        "seq_lens": Tensor(
            ["batch_size"],
            dtype="int32",
            optional=not rope_quant,
            description="Original KV lengths bounding the SWA validity window.",
        ),
    }
    if not rope_quant:
        inputs.update(
            {
                "swa_topk_lens": Tensor(
                    ["num_index_rows"],
                    dtype="int32",
                    optional=True,
                    description="SM120 active SWA segment length per row.",
                ),
                "extra_sparse_indices": Tensor(
                    ["num_index_rows", "extra_topk"],
                    dtype="int32",
                    optional=True,
                    description="SM120 / CAKE compressed segment table.",
                ),
                "extra_sparse_topk_lens": Tensor(
                    ["num_index_rows"],
                    dtype="int32",
                    optional=True,
                    description="Active compressed segment length per row.",
                ),
                "sparse_topk_lens_offset": Scalar(
                    "int32",
                    optional=True,
                    description="CAKE in-kernel offset added to every length entry.",
                ),
            }
        )
    inputs.update(
        {
            "remapped_sparse_indices_buffer": Tensor(
                ["num_index_rows", "sparse_topk"],
                dtype="int32",
                optional=True,
                description="TRTLLM-GEN scratch for strided-pool index remapping.",
            ),
            "sparse_indices_are_storage_offsets": Scalar(
                "bool",
                optional=True,
                description="Whether sparse_indices already address storage rows.",
            ),
            "multi_ctas_kv_counter_buffer": Tensor(
                ["counter_bytes"],
                dtype="uint8",
                optional=True,
                description="Caller-owned TRTLLM-GEN multi-CTA KV counters.",
            ),
            "enable_pdl": Scalar("bool", optional=True),
            "backend": Scalar(
                "string",
                optional=True,
                description="'auto', 'trtllm-gen', 'sparse' or 'cake'.",
            ),
            "kv_cache_format": Scalar(
                "string",
                optional=True,
                description=(
                    "'fp8', 'nvfp4', 'fp8_dsv41', 'fp8_dsv41_fp4_ca', "
                    "'fp8_dsv41_inline' or 'fp8_dsv41_inline_fp4_ca'."
                ),
            ),
        }
    )
    return inputs


def _make_dsv4_sparse_mla_trace(ragged: bool, kv_form: str, rope_quant: bool):
    query_dims, output_dims, query_axes, query_inputs, rows = _dsv4_query_io(ragged)
    route = "_rope_quant" if rope_quant else ""
    form = "ragged" if ragged else "dense"
    axes = {
        **query_axes,
        **_DSV4_HEAD_AXES,
        **_dsv4_kv_cache_axes(kv_form, "swa", extract=False),
        **_dsv4_kv_cache_axes(kv_form, "compressed", extract=True),
        "num_index_rows": Var(
            description=(
                "Metadata rows; fewer than the query tokens only for padded "
                "TRTLLM-GEN / CAKE batches."
            )
        ),
        "sparse_topk": Const(abbrev="topk"),
        "workspace_bytes": Var(),
        "counter_bytes": Var(),
    }
    if not rope_quant:
        axes["extra_topk"] = Const(
            abbrev="xtopk", extract=_dsv4_optional_dim("extra_sparse_indices", 1)
        )
        axes["inline_scales"] = Const(
            abbrev="inline",
            description="1 for the inline-scale DSv4.1 cache records.",
            extract=_dsv4_inline_scales,
        )
    inputs: _TraceIO = {
        "query": Tensor(query_dims, description="BF16 or FP8 E4M3 query."),
        "swa_kv_cache": _dsv4_kv_cache_input(kv_form, "swa", optional=False),
        "workspace_buffer": Tensor(["workspace_bytes"], dtype="uint8"),
        "compressed_kv_cache": _dsv4_kv_cache_input(
            kv_form, "compressed", optional=not rope_quant
        ),
        **_dsv4_sparse_mla_metadata_inputs(rope_quant=rope_quant),
        **query_inputs,
        **_DSV4_SCALE_INPUTS,
    }
    constraints = [
        "head_dim == 512",
        "num_heads in (8, 16, 32, 64, 128)",
        f"num_index_rows <= {rows}",
    ]
    if rope_quant:
        axes.update(
            {
                "num_q_tokens": Var(description="Query tokens (sum_q)."),
                "num_rope_quant_groups": Const(abbrev="", value=16),
                "rope_quant_group_width": Const(abbrev="", value=4096),
                "rope_quant_heads_per_group": Const(abbrev="", value=8),
                "max_position": Var(),
                "rope_dim": Const(abbrev=""),
            }
        )
        inputs["dsv4_inv_rope_cos_sin_cache"] = Tensor(
            ["max_position", "rope_dim"],
            dtype="float32",
            description="Per-position [cos(32), sin(32)] for interleaved RoPE.",
        )
        outputs: _TraceIO = {
            "output": Tensor(
                [
                    "num_q_tokens",
                    "num_rope_quant_groups",
                    "rope_quant_group_width",
                ],
                dtype="float8_e4m3fn",
                param="out",
                description="Group-major FP8 output, strides (4096, sum_q * 4096, 1).",
            ),
            "output_scale": Tensor(
                [
                    "num_q_tokens",
                    "num_rope_quant_groups",
                    "rope_quant_heads_per_group",
                ],
                dtype="int32",
                param="dsv4_output_scale",
                description="Packed UE8M0 scales, one int32 per 512-wide head.",
            ),
        }
        constraints += ["num_heads == 128", "rope_dim == 64", f"num_q_tokens == {rows}"]
        description_route = (
            "TRTLLM-GEN RopeQuant epilogue: FP8 E4M3 Q/KV, 128 heads, fused "
            "inverse RoPE and FP8 quantization of the output."
        )
    else:
        outputs = {
            "output": Tensor(output_dims, dtype="bfloat16", param="out"),
        }
        description_route = (
            "Covers TRTLLM-GEN (SM100/SM103/SM107, combined SWA + compressed "
            "table), SM120 packed sparse (separate SWA and compressed "
            "segments) and CAKE kernels."
        )
    return TraceTemplate(
        op_type="sparse_mla_dsv4",
        name_prefix=f"sparse_mla_dsv4_{form}_{kv_form}{route}",
        description=(
            "DeepSeek-V4 sparse MLA decode over a 128-token sliding-window "
            "(SWA) KV pool plus a compressed KV pool, head dim 512. "
            + description_route
        ),
        axes=axes,
        inputs=inputs,
        outputs=outputs,
        constraints=constraints,
        tags=[*_DSV4_TAGS, "route:rope_quant" if rope_quant else "route:default"],
    )


def _make_dsv4_sparse_mla_hca_trace(kv_form: str):
    query_dims, output_dims, query_axes, _, rows = _dsv4_query_io(False)
    return TraceTemplate(
        op_type="sparse_mla_dsv4",
        name_prefix=f"sparse_mla_dsv4_hca_{kv_form}",
        description=(
            "DeepSeek-V4 sparse MLA decode through the CuTe DSL HCA kernel "
            "(backend='cute-dsl', SM100/SM103). The SWA stream gathers "
            "absolute token rows; the compressed stream reads physical pages. "
            "Dense FP8 E4M3 query and KV pools, BF16 output."
        ),
        axes={
            **query_axes,
            **_DSV4_HEAD_AXES,
            **_dsv4_kv_cache_axes(kv_form, "swa", extract=False),
            **_dsv4_kv_cache_axes(kv_form, "compressed", extract=False),
            "num_q_rows": Var(description="Query rows (batch_size * q_len)."),
            "swa_window": Const(abbrev="win"),
            "max_compressed_pages": Var(),
            "workspace_bytes": Var(),
        },
        inputs={
            "query": Tensor(query_dims),
            "swa_kv_cache": _dsv4_kv_cache_input(kv_form, "swa", optional=False),
            "workspace_buffer": Tensor(["workspace_bytes"], dtype="uint8"),
            "compressed_kv_cache": _dsv4_kv_cache_input(
                kv_form, "compressed", optional=False
            ),
            "sparse_topk_lens": Tensor(
                ["num_q_rows"],
                dtype="int32",
                description="Visible window-plus-compressed slots per row.",
            ),
            "swa_topk_lens": Tensor(
                ["num_q_rows"],
                dtype="int32",
                description="Visible sliding-window length per row (0-128).",
            ),
            "hca_swa_indices": Tensor(
                ["num_q_rows", "swa_window"],
                dtype="int32",
                description="Absolute SWA token rows; ring wraparound allowed.",
            ),
            "hca_compressed_block_tables": Tensor(
                ["num_q_rows", "max_compressed_pages"],
                dtype="int32",
                description="Compressed-pool page IDs per query row.",
            ),
            "hca_seq_lens": Tensor(
                ["batch_size"],
                dtype="int32",
                description="Backing HCA slot count (window + compressed) per request.",
            ),
            "backend": Scalar("string", description="Always 'cute-dsl'."),
            "hca_is_causal": Scalar("bool", optional=True),
            "hca_use_persistent": Scalar("bool", optional=True),
            **_DSV4_SCALE_INPUTS,
        },
        outputs={"output": Tensor(output_dims, dtype="bfloat16", param="out")},
        constraints=[
            "head_dim == 512",
            "num_heads in (8, 16, 32, 64, 128)",
            f"num_q_rows == {rows}",
            "swa_window == 128",
        ],
        tags=[*_DSV4_TAGS, "route:hca", "backend:cute-dsl"],
    )


def _make_dsv4_sparse_mla_hca_page_aligned_trace(kv_form: str):
    query_dims, output_dims, query_axes, _, rows = _dsv4_query_io(False)
    return TraceTemplate(
        op_type="sparse_mla_dsv4",
        name_prefix=f"sparse_mla_dsv4_hca_page_aligned_{kv_form}",
        description=(
            "DeepSeek-V4 sparse MLA decode through the CuTe DSL HCA kernel "
            "(backend='cute-dsl', SM100/SM103) from TRTLLM-GEN combined "
            "metadata. With hca_sparse_indices_format='compressed-page-aligned' "
            "the call validates the combined table, derives the HCA gather "
            "indices, compressed block table, hca_seq_lens and swa_topk_lens, "
            "synchronizes the device and launches the decode. Not CUDA Graph "
            "capture safe. Dense FP8 E4M3 query and KV pools, BF16 output."
        ),
        axes={
            **query_axes,
            **_DSV4_HEAD_AXES,
            **_dsv4_kv_cache_axes(kv_form, "swa", extract=False),
            **_dsv4_kv_cache_axes(kv_form, "compressed", extract=False),
            "num_index_rows": Var(description="Metadata rows (batch_size * q_len)."),
            "sparse_topk": Const(abbrev="topk"),
            "workspace_bytes": Var(),
        },
        inputs={
            "query": Tensor(query_dims),
            "swa_kv_cache": _dsv4_kv_cache_input(kv_form, "swa", optional=False),
            "workspace_buffer": Tensor(["workspace_bytes"], dtype="uint8"),
            "sparse_indices": Tensor(
                ["num_index_rows", "sparse_topk"],
                dtype="int32",
                description=(
                    "Combined table: absolute SWA token rows, then the "
                    "canonical page_id * page_size + page_offset expansion of "
                    "the compressed segment."
                ),
            ),
            "compressed_kv_cache": _dsv4_kv_cache_input(
                kv_form, "compressed", optional=False
            ),
            "sparse_topk_lens": Tensor(
                ["num_index_rows"],
                dtype="int32",
                description="128 + floor(visible_raw_len / 128) per row.",
            ),
            "seq_lens": Tensor(
                ["batch_size"],
                dtype="int32",
                description="Original KV lengths; at least q_len_per_request.",
            ),
            "backend": Scalar("string", description="Always 'cute-dsl'."),
            "hca_sparse_indices_format": Scalar(
                "string", description="Always 'compressed-page-aligned'."
            ),
            "hca_is_causal": Scalar("bool", optional=True),
            "hca_use_persistent": Scalar("bool", optional=True),
            **_DSV4_SCALE_INPUTS,
        },
        outputs={"output": Tensor(output_dims, dtype="bfloat16", param="out")},
        constraints=[
            "head_dim == 512",
            "num_heads in (8, 16, 32, 64, 128)",
            f"num_index_rows == {rows}",
            "sparse_topk >= 128",
            "sparse_topk % 4 == 0",
        ],
        tags=[*_DSV4_TAGS, "route:hca_page_aligned", "backend:cute-dsl"],
    )


_DSV4_SPARSE_MLA_TRACES = {
    (ragged, kv_form, rope_quant): _make_dsv4_sparse_mla_trace(
        ragged, kv_form, rope_quant
    )
    for ragged in (False, True)
    for kv_form in _DSV4_KV_CACHE_DIMS
    for rope_quant in (False, True)
}
_DSV4_SPARSE_MLA_HCA_TRACES = {
    kv_form: _make_dsv4_sparse_mla_hca_trace(kv_form) for kv_form in _DSV4_KV_CACHE_DIMS
}
_DSV4_SPARSE_MLA_HCA_PAGE_ALIGNED_TRACES = {
    kv_form: _make_dsv4_sparse_mla_hca_page_aligned_trace(kv_form)
    for kv_form in _DSV4_KV_CACHE_DIMS
}


def trtllm_batch_decode_sparse_mla_dsv4_trace_dispatch(**kwargs):
    swa_kv_cache = kwargs.get("swa_kv_cache")
    if not isinstance(swa_kv_cache, torch.Tensor):
        return None
    if swa_kv_cache.ndim == 3:
        kv_form = "3d"
    else:
        kv_form = "nhd" if kwargs.get("kv_layout") == "NHD" else "hnd"
    ragged = kwargs.get("cum_seq_lens_q") is not None
    if kwargs.get("backend") == "cute-dsl":
        if ragged:
            raise NotImplementedError("HCA DSv4 sparse MLA accepts dense queries only")
        if kwargs.get("hca_sparse_indices_format") is None:
            return _DSV4_SPARSE_MLA_HCA_TRACES[kv_form]
        return _DSV4_SPARSE_MLA_HCA_PAGE_ALIGNED_TRACES[kv_form]
    rope_quant = kwargs.get("dsv4_inv_rope_cos_sin_cache") is not None
    return _DSV4_SPARSE_MLA_TRACES[(ragged, kv_form, rope_quant)]


trtllm_batch_decode_sparse_mla_dsv4_trace_dispatch.templates = [  # type: ignore[attr-defined]
    *_DSV4_SPARSE_MLA_TRACES.values(),
    *_DSV4_SPARSE_MLA_HCA_TRACES.values(),
    *_DSV4_SPARSE_MLA_HCA_PAGE_ALIGNED_TRACES.values(),
]


# ── XQA batch decode (non-MLA) ────────────────────────────────────────────────


@torch.no_grad()
def _xqa_batch_decode_reference(
    query,
    kv_cache,
    workspace_buffer,
    block_tables,
    seq_lens,
    max_seq_len,
    **kwargs,
):
    """Reference for xqa_batch_decode_with_kv_cache.

    Same semantic as trtllm_batch_decode (paged attention on an [num_pages,
    kv_cache_dim, num_kv_heads, page_size, head_dim] HND cache or a
    ``(k_cache, v_cache)`` NHD tuple), shared here so the two XQA-vs-TRT-LLM
    backends trace-compare against the same math.
    """
    # Accept tuple kv_cache by synthesizing an interleaved tensor view.
    if isinstance(kv_cache, tuple):
        k_cache, v_cache = kv_cache
        kv_cache = torch.stack([k_cache, v_cache], dim=1)
    return _trtllm_paged_attention_reference(
        query, kv_cache, block_tables, seq_lens, causal=False, **kwargs
    )


xqa_batch_decode_trace = TraceTemplate(
    op_type="xqa",
    name_prefix="xqa_batch_decode",
    description=(
        "SM100+/SM120+ XQA paged decode wrapper (batch). Accepts both the "
        "5-D interleaved [num_pages, kv_cache_dim, num_kv_heads, page_size, "
        "head_dim] tensor and a (k_cache, v_cache) tuple (NHD). Semantics "
        "match the regular XQA kernel but at the batch-wrapper API level "
        "(sglang/vllm's trtllm-gen XQA entry point)."
    ),
    axes=_TRTLLM_AXES,
    inputs={
        "query": Tensor(["num_tokens", "num_heads", "head_dim"]),
        "kv_cache": Tensor(
            ["num_pages", "kv_cache_dim", "num_kv_heads", "page_size", "head_dim"],
            description="Paged KV cache (5-D HND or 2-tuple NHD).",
        ),
        "block_tables": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
        ),
        "seq_lens": Tensor(["batch_size"], dtype="int32"),
        "max_seq_len": Scalar("int32"),
        "bmm1_scale": Scalar(
            "float32", optional=True, description="Scale applied after Q @ K^T."
        ),
        "bmm2_scale": Scalar(
            "float32", optional=True, description="Scale applied after softmax @ V."
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="query"),
    },
    tags=["status:verified", "stage:decode", "backend:xqa"],
    reference=_xqa_batch_decode_reference,
)
xqa_batch_decode_trace.axes["max_pages_per_seq"] = Var(
    description="Maximum number of pages per sequence (block_tables width)."
)


# ── XQA batch decode MLA (DeepSeek-style) ─────────────────────────────────────

# Same math as trtllm_batch_decode_with_kv_cache_mla — the XQA variant is
# just the SM120/121 codegen-based backend for the same op.

xqa_batch_decode_mla_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="xqa_batch_decode_mla",
    description=(
        "SM120+ XQA MLA paged decode wrapper. Same math as "
        "trtllm_batch_decode_with_kv_cache_mla: Q is concatenated "
        "[Q_nope, Q_pe] with head_dim_qk = kv_lora_rank + qk_rope_head_dim; "
        "KV cache is [ckv ‖ kpe]. Output dim equals kv_lora_rank. The XQA "
        "MLA kernel requires FP8 e4m3 Q/KV; the reference accepts dequantized "
        "float inputs for correctness comparison."
    ),
    axes={
        "batch_size": Var(),
        "q_len_per_request": Var(description="Query length per request (must be 1)."),
        "num_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "kv_lora_rank": Const(abbrev="ckv"),
        "qk_rope_head_dim": Const(abbrev="kpe"),
        "qk_nope_head_dim": Const(abbrev="nope"),
        "num_pages": Var(),
        "kv_pad_dim": Const(
            abbrev="",
            description="Always 1; backwards-compat singleton dim in the rank-4 kv_cache layout.",
        ),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(),
        "workspace_size": Var(description="Workspace buffer length in bytes."),
    },
    inputs={
        "query": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "head_dim_qk"],
        ),
        "kv_cache": Tensor(
            ["num_pages", "kv_pad_dim", "page_size", "head_dim_qk"],
        ),
        "workspace_buffer": Tensor(["workspace_size"], dtype="uint8"),
        "qk_nope_head_dim": Scalar("int32"),
        "kv_lora_rank": Scalar("int32"),
        "qk_rope_head_dim": Scalar("int32"),
        "block_tables": Tensor(["batch_size", "max_pages_per_seq"], dtype="int32"),
        "seq_lens": Tensor(["batch_size"], dtype="int32"),
        "max_seq_len": Scalar("int32"),
        "bmm1_scale": Scalar("float32", optional=True),
        "bmm2_scale": Scalar("float32", optional=True),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "kv_lora_rank"],
            dtype_from="query",
        ),
    },
    tags=["status:verified", "stage:decode", "backend:xqa", "mla"],
    reference=_trtllm_batch_decode_mla_reference,
)


# ── Concat MLA K (DeepSeek) ──────────────────────────────────────────────────


@torch.no_grad()
def _concat_mla_k_reference(k, k_nope, k_rope, **_unused):
    """Reference for concat_mla_k: writes ``[k_nope ‖ broadcast(k_rope)]``
    into the output tensor in-place.

    Layouts:
      - k:      [num_tokens, num_heads, nope_dim + rope_dim]
      - k_nope: [num_tokens, num_heads, nope_dim]
      - k_rope: [num_tokens, 1,         rope_dim] (broadcast across heads)
    """
    num_tokens, num_heads, total_dim = k.shape
    nope_dim = k_nope.shape[-1]
    k[..., :nope_dim] = k_nope
    k[..., nope_dim:] = k_rope.expand(num_tokens, num_heads, -1)
    return k


def _concat_mla_k_init(
    *,
    num_tokens: int,
    num_heads: int = 128,
    nope_dim: int = 128,
    rope_dim: int = 64,
    total_dim: int = 0,  # derived
    num_heads_broadcast: int = 1,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.concat_mla_k``."""
    del total_dim, num_heads_broadcast
    torch.manual_seed(seed)
    full_dim = nope_dim + rope_dim
    k = torch.empty(
        num_tokens, num_heads, full_dim, dtype=torch.bfloat16, device=device
    )
    k_nope = torch.randn(
        num_tokens, num_heads, nope_dim, dtype=torch.bfloat16, device=device
    )
    k_rope = torch.randn(num_tokens, 1, rope_dim, dtype=torch.bfloat16, device=device)
    return {"k": k, "k_nope": k_nope, "k_rope": k_rope}


concat_mla_k_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="concat_mla_k",
    description=(
        "DeepSeek MLA K concatenation: broadcasts the per-head-shared RoPE "
        "key (k_rope) across all Q heads and writes ``[k_nope ‖ k_rope]`` "
        "into an output buffer. In-place (mutates k)."
    ),
    axes={
        "num_tokens": Var(),
        "num_heads": Const(abbrev="h"),
        "nope_dim": Const(abbrev="nope"),
        "rope_dim": Const(abbrev="rope"),
        "total_dim": Const(description="nope_dim + rope_dim.", abbrev="d"),
    },
    inputs={
        "k": Tensor(
            ["num_tokens", "num_heads", "total_dim"],
            description="Output buffer (mutated in place).",
        ),
        "k_nope": Tensor(["num_tokens", "num_heads", "nope_dim"]),
        "k_rope": Tensor(
            ["num_tokens", "num_heads_broadcast", "rope_dim"],
            description="Shared across heads (broadcast dim = 1).",
        ),
    },
    outputs={
        "k": Tensor(
            ["num_tokens", "num_heads", "total_dim"],
            dtype_from="k_nope",
            description="Concatenated [k_nope ‖ k_rope] (in-place).",
        ),
    },
    tags=["status:verified", "mla"],
    reference=_concat_mla_k_reference,
    init=_concat_mla_k_init,
)
concat_mla_k_trace.axes["num_heads_broadcast"] = Const(
    description="Always 1 (k_rope is shared across heads).", abbrev=""
)


# ── Concat + fp8 quantize MLA K/V (DeepSeek / Kimi context chunks) ───────────


@torch.no_grad()
def _concat_mla_kv_quant_fp8_reference(
    kv_nope, k_pe, key=None, value=None, nope_dim=128, **_unused
):
    """Reference for concat_mla_kv_quant_fp8: saturating fp8 e4m3 cast of
    ``kv_nope = [k_nope | v]`` and of the head-shared ``k_pe``, laid out as
    ``key = [k_nope ‖ broadcast(k_pe)]`` and ``value = v``.

    Layouts:
      - kv_nope: [num_tokens, num_heads, nope_dim + v_dim]  bf16
      - k_pe:    [num_tokens, rope_dim]                     bf16 (shared across heads)
      - key:     [num_tokens, num_heads, nope_dim + rope_dim]  float8_e4m3fn
      - value:   [num_tokens, num_heads, v_dim]                float8_e4m3fn
    ``Tensor.to(float8_e4m3fn)`` saturates on torch >= 2.13 (finite overflow
    and +-inf -> +-448, NaN -> NaN); the kernel is byte-exact with that cast.
    """
    fp8 = torch.float8_e4m3fn
    num_tokens, num_heads, _ = kv_nope.shape
    k_pe = k_pe.reshape(num_tokens, 1, k_pe.shape[-1])
    kv_fp8 = kv_nope.to(fp8)
    key_out = torch.cat(
        [kv_fp8[..., :nope_dim], k_pe.to(fp8).expand(num_tokens, num_heads, -1)],
        dim=-1,
    )
    value_out = kv_fp8[..., nope_dim:].contiguous()
    if key is not None:
        key.copy_(key_out)
        key_out = key
    if value is not None:
        value.copy_(value_out)
        value_out = value
    return key_out, value_out


def _concat_mla_kv_quant_fp8_init(
    *,
    num_tokens: int,
    num_heads: int = 12,
    kv_dim: int = 256,
    rope_dim: int = 64,
    qk_dim: int = 0,  # derived: nope_dim + rope_dim
    v_dim: int = 0,  # derived: kv_dim - nope_dim
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``flashinfer.concat_mla_kv_quant_fp8``."""
    del qk_dim, v_dim
    torch.manual_seed(seed)
    kv_nope = torch.randn(
        num_tokens, num_heads, kv_dim, dtype=torch.bfloat16, device=device
    )
    k_pe = torch.randn(num_tokens, rope_dim, dtype=torch.bfloat16, device=device)
    return {"kv_nope": kv_nope, "k_pe": k_pe}


concat_mla_kv_quant_fp8_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="concat_mla_kv_quant_fp8",
    description=(
        "MLA context K/V pack with fp8 e4m3 quantization: casts the per-head "
        "``kv_nope = [k_nope | v]`` projection and the head-shared RoPE key "
        "``k_pe`` to float8_e4m3fn (saturating) and writes ``key = [k_nope ‖ "
        "k_pe]`` and ``value = v`` as contiguous buffers for a ragged MLA "
        "prefill kernel, in one memory pass."
    ),
    axes={
        "num_tokens": Var(),
        "num_heads": Const(abbrev="h"),
        "kv_dim": Const(
            description="nope_dim + v_dim (kv_nope last dim).", abbrev="kv"
        ),
        "rope_dim": Const(abbrev="rope"),
        # Output-only dims (derived: qk_dim = nope_dim + rope_dim, v_dim =
        # kv_dim - nope_dim; nope_dim defaults to 128).
        "qk_dim": Var(description="nope_dim + rope_dim (key last dim)."),
        "v_dim": Var(description="kv_dim - nope_dim (value last dim)."),
    },
    inputs={
        "kv_nope": Tensor(
            ["num_tokens", "num_heads", "kv_dim"],
            description="[k_nope | v] per head, bf16.",
        ),
        "k_pe": Tensor(
            ["num_tokens", "rope_dim"],
            description="RoPE'd key shared across heads, bf16.",
        ),
    },
    outputs={
        "key": Tensor(
            ["num_tokens", "num_heads", "qk_dim"],
            dtype="float8_e4m3fn",
            description="[k_nope ‖ k_pe] per head, saturating e4m3.",
        ),
        "value": Tensor(
            ["num_tokens", "num_heads", "v_dim"],
            dtype="float8_e4m3fn",
            description="v per head, saturating e4m3.",
        ),
    },
    tags=["status:verified", "mla"],
    reference=_concat_mla_kv_quant_fp8_reference,
    init=_concat_mla_kv_quant_fp8_init,
)


# ── cuDNN paged attention ─────────────────────────────────────────────────────

_CUDNN_PAGED_AXES: dict[str, Var | Const] = {
    "batch_size": Var(),
    "total_num_pages": Var(),
    "num_pages_per_seq": Var(
        description="block_tables.shape[-1]; max pages used by any seq."
    ),
    "num_heads_qo": Const(abbrev="h"),
    "num_heads_kv": Const(abbrev="kv"),
    "head_dim": Const(abbrev="d"),
    "page_size": Const(abbrev="ps"),
}

# Decode-only: q / output carry batch_size * q_len_per_req rows (one request's
# rows consecutive), while block_tables and the per-request lengths keep
# batch_size rows. Kept out of _CUDNN_PAGED_AXES because prefill uses that map
# with num_tokens.
_CUDNN_PAGED_DECODE_AXES: dict[str, Var | Const] = {
    **_CUDNN_PAGED_AXES,
    "num_q_rows": Var(
        description="q.shape[0] = batch_size * q_len_per_req (batch_size for one-token decode)."
    ),
}


@torch.no_grad()
def _cudnn_batch_decode_reference(
    q, k_cache, v_cache, scale, workspace_buffer, max_sequence_kv, **kwargs
):
    """Reference for cudnn_batch_decode_with_kv_cache.

    K/V layout: [total_num_pages, num_heads_kv, page_size, head_dim] (HND).
    block_tables: [batch_size, num_pages_per_seq] gathers per-sequence pages.
    actual_seq_lens_kv (optional) gives the true length of each sequence.
    q has batch_size * q_len_per_req rows (consecutive rows per request);
    with q_len_per_req > 1 row i of a request sees keys 0 .. kv_len -
    q_len_per_req + i (bottom-right causal). window_left >= 0 keeps only the
    window_left keys before that diagonal position plus the position itself.
    sinks[h] joins the softmax denominator as one extra logit with a zero
    value row.
    """
    q_len = int(kwargs.get("q_len_per_req") or 1)
    window_left = kwargs.get("window_left")
    window_left = -1 if window_left is None else int(window_left)
    sinks = kwargs.get("sinks")
    rows, num_heads_qo, head_dim = q.shape
    batch_size = rows // q_len
    _, num_heads_kv, page_size, _ = k_cache.shape
    gqa_ratio = num_heads_qo // num_heads_kv
    block_tables = kwargs.get("block_tables")
    actual_seq_lens_kv = kwargs.get("actual_seq_lens_kv")
    output = torch.zeros_like(q, dtype=torch.float32)
    for b in range(batch_size):
        if block_tables is None:
            pages = torch.tensor([b], device=q.device, dtype=torch.long)
        else:
            row = block_tables[b]
            pages = row[row >= 0].to(torch.long)
        kv_len = (
            int(actual_seq_lens_kv[b].item())
            if actual_seq_lens_kv is not None
            else int(max_sequence_kv)
        )
        # Gather + flatten: [num_heads_kv, L, head_dim] after permute.
        k_b = (
            k_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_heads_kv, -1, head_dim)[:, :kv_len]
        )
        v_b = (
            v_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_heads_kv, -1, head_dim)[:, :kv_len]
        )
        for i in range(q_len):
            r = b * q_len + i
            hi = kv_len - q_len + i + 1  # keys 0 .. hi-1 are visible
            lo = max(0, hi - 1 - window_left) if window_left >= 0 else 0
            for h in range(num_heads_qo):
                kv_h = h // gqa_ratio
                logits = torch.matmul(
                    q[r, h].to(torch.float32), k_b[kv_h][lo:hi].to(torch.float32).T
                ) * float(scale)
                if sinks is not None:
                    logits = torch.cat([logits, sinks[h].to(torch.float32).reshape(1)])
                attn = torch.softmax(logits, dim=-1)
                if sinks is not None:
                    attn = attn[:-1]
                output[r, h] = torch.matmul(attn, v_b[kv_h][lo:hi].to(torch.float32))
    return output.to(q.dtype)


@torch.no_grad()
def _cudnn_batch_prefill_reference(
    q,
    k_cache,
    v_cache,
    scale,
    workspace_buffer,
    max_token_per_sequence,
    max_sequence_kv,
    actual_seq_lens_q,
    actual_seq_lens_kv,
    causal,
    return_lse,
    **kwargs,
):
    """Reference for cudnn_batch_prefill_with_kv_cache (variable-length)."""
    num_tokens, num_heads_qo, head_dim = q.shape
    _, num_heads_kv, page_size, _ = k_cache.shape
    gqa_ratio = num_heads_qo // num_heads_kv
    block_tables = kwargs.get("block_tables")
    batch_size = actual_seq_lens_q.shape[0]
    q_offsets = torch.cat(
        [
            torch.zeros(1, dtype=torch.int64, device=q.device),
            actual_seq_lens_q.to(torch.int64).cumsum(0),
        ]
    )
    output = torch.zeros_like(q, dtype=torch.float32)
    lse = torch.full(
        (num_tokens, num_heads_qo),
        -float("inf"),
        dtype=torch.float32,
        device=q.device,
    )
    for b in range(batch_size):
        q_start = int(q_offsets[b].item())
        q_end = int(q_offsets[b + 1].item())
        if q_end <= q_start:
            continue
        kv_len = int(actual_seq_lens_kv[b].item())
        if block_tables is None:
            pages = torch.tensor([b], device=q.device, dtype=torch.long)
        else:
            row = block_tables[b]
            pages = row[row >= 0].to(torch.long)
        k_b = (
            k_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_heads_kv, -1, head_dim)[:, :kv_len]
        )
        v_b = (
            v_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_heads_kv, -1, head_dim)[:, :kv_len]
        )
        qi = q_end - q_start
        delta = kv_len - qi
        for h in range(num_heads_qo):
            kv_h = h // gqa_ratio
            qh = q[q_start:q_end, h].to(torch.float32)
            logits = torch.matmul(qh, k_b[kv_h].to(torch.float32).T) * float(scale)
            if causal:
                mask = torch.full_like(logits, float("-inf"))
                for i in range(qi):
                    mask[i, : i + 1 + max(0, delta)] = 0.0
                logits = logits + mask
            lse[q_start:q_end, h] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
            attn = torch.softmax(logits, dim=-1)
            output[q_start:q_end, h] = torch.matmul(attn, v_b[kv_h].to(torch.float32))
    return (output.to(q.dtype), lse if return_lse else None)


cudnn_batch_decode_trace = TraceTemplate(
    op_type="cudnn_paged",
    name_prefix="cudnn_batch_decode",
    description=(
        "Standalone cuDNN paged decode. Separate k_cache/v_cache "
        "[total_num_pages, Hkv, page_size, D], rectangular block_tables, "
        "single sm_scale. No plan() — block_tables passed at call time. "
        "q has num_q_rows = batch_size * q_len_per_req rows."
    ),
    axes=_CUDNN_PAGED_DECODE_AXES,
    inputs={
        "q": Tensor(["num_q_rows", "num_heads_qo", "head_dim"]),
        "k_cache": Tensor(["total_num_pages", "num_heads_kv", "page_size", "head_dim"]),
        "v_cache": Tensor(["total_num_pages", "num_heads_kv", "page_size", "head_dim"]),
        "scale": Scalar("float32", description="Softmax scale, typically 1/sqrt(d)."),
        "max_sequence_kv": Scalar(
            "int32", description="Maximum K/V sequence length (s_kv_max)."
        ),
        "block_tables": Tensor(
            ["batch_size", "num_pages_per_seq"],
            dtype="int32",
            optional=True,
            description="Per-sequence page-id mapping.",
        ),
        "q_len_per_req": Scalar(
            "int32",
            optional=True,
            description=(
                "Query rows per request; q then has batch_size * q_len_per_req "
                "rows and > 1 applies the bottom-right causal diagonal."
            ),
        ),
        "window_left": Scalar(
            "int32",
            optional=True,
            description="Sliding-window keys before the diagonal position; -1 = none.",
        ),
        "sinks": Tensor(
            ["num_heads_qo"],
            dtype="float32",
            optional=True,
            description="Per-head attention sink logits (one extra softmax column).",
        ),
    },
    outputs={
        "output": Tensor(["num_q_rows", "num_heads_qo", "head_dim"], dtype_from="q"),
    },
    tags=["status:verified", "stage:decode", "backend:cudnn"],
    reference=_cudnn_batch_decode_reference,
)

cudnn_batch_prefill_trace = TraceTemplate(
    op_type="cudnn_paged",
    name_prefix="cudnn_batch_prefill",
    description=(
        "Standalone cuDNN paged prefill with variable-length sequences. "
        "Per-seq lengths via actual_seq_lens_q/kv (not indptr); accepts "
        "paged (block_tables) or contiguous K/V. No plan()."
    ),
    axes={
        **_CUDNN_PAGED_AXES,
        "num_tokens": Var(description="Total query tokens across the batch."),
    },
    inputs={
        "q": Tensor(["num_tokens", "num_heads_qo", "head_dim"]),
        "k_cache": Tensor(["total_num_pages", "num_heads_kv", "page_size", "head_dim"]),
        "v_cache": Tensor(["total_num_pages", "num_heads_kv", "page_size", "head_dim"]),
        "scale": Scalar("float32", description="Softmax scale."),
        "max_token_per_sequence": Scalar(
            "int32", description="Maximum query tokens per sequence."
        ),
        "max_sequence_kv": Scalar("int32", description="Maximum K/V sequence length."),
        "actual_seq_lens_q": Tensor(
            ["batch_size"],
            dtype="int32",
            description="Actual query sequence length per batch entry.",
        ),
        "actual_seq_lens_kv": Tensor(
            ["batch_size"],
            dtype="int32",
            description="Actual KV sequence length per batch entry.",
        ),
        "block_tables": Tensor(
            ["batch_size", "num_pages_per_seq"],
            dtype="int32",
            optional=True,
        ),
        "causal": Scalar("int32", description="Bool: apply causal mask."),
        "return_lse": Scalar("int32", description="Bool: also return LSE."),
    },
    outputs={
        "output": Tensor(["num_tokens", "num_heads_qo", "head_dim"], dtype_from="q"),
        "lse": Tensor(
            ["num_tokens", "num_heads_qo"],
            dtype="float32",
            optional=True,
            description="Only produced when return_lse=True.",
        ),
    },
    tags=["status:verified", "stage:prefill", "backend:cudnn"],
    reference=_cudnn_batch_prefill_reference,
)


# ── Misc wrapper .run() templates ────────────────────────────────────────────
# These six wrappers live on top of existing kernels; their trace schemas
# follow their Python-level run() signatures.


def _batch_attention_run_init(
    *,
    num_qo_tokens: int = 1,
    num_qo_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    num_pages: int = 1,
    page_size: int = 16,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``BatchDecodeWithPagedKVCacheWrapper.run``."""
    torch.manual_seed(seed)
    q = torch.randn(
        num_qo_tokens, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_cache = torch.randn(
        num_pages,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    kv_indptr = torch.tensor([0, num_pages], dtype=torch.int32, device=device)
    kv_indices = torch.arange(num_pages, dtype=torch.int32, device=device)
    kv_last_page_len = torch.tensor([page_size], dtype=torch.int32, device=device)
    return {
        "plan": {
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "kv_last_page_len": kv_last_page_len,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "page_size": int(page_size),
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
        },
        "run": {
            "q": q,
            "kv_cache": (k_cache, v_cache),
        },
    }


batch_attention_run_trace = TraceTemplate(
    op_type="gqa_paged",
    name_prefix="batch_attention_run",
    description=(
        "BatchAttention.run(): unified decode+prefill wrapper with paged KV "
        "cache (tuple or interleaved tensor). plan() bakes in routing; run() "
        "takes q and paged kv_cache."
    ),
    axes={
        "num_qo_tokens": Var(description="Total query tokens."),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Var(
            description="Set during plan(); not a dim of the run() signature."
        ),
        "head_dim": Const(abbrev="d"),
    },
    inputs={
        "q": Tensor(["num_qo_tokens", "num_qo_heads", "head_dim"]),
        "kv_cache": Tensor(
            ["num_qo_tokens", "num_qo_heads", "head_dim"],
            description="Paged KV cache tensor or tuple (layout varies).",
        ),
    },
    outputs={
        "output": Tensor(["num_qo_tokens", "num_qo_heads", "head_dim"], dtype_from="q"),
        "lse": Tensor(
            ["num_qo_tokens", "num_qo_heads"],
            dtype="float32",
            description="The 2-based log-sum-exp of attention logits.",
        ),
    },
    tags=["status:verified"],
    init=_batch_attention_run_init,
)


_POD_AXES: dict[str, Var | Const] = {
    "num_qo_heads": Const(abbrev="h"),
    "num_kv_heads": Const(abbrev="kv"),
    "head_dim": Const(abbrev="d"),
    "prefill_len": Var(description="Total prefill query tokens."),
    "decode_batch_size": Var(description="Number of decode queries."),
    "num_pages": Var(),
    "page_size": Const(abbrev="ps"),
}


def _pod_with_paged_kv_cache_run_init(
    *,
    prefill_len: int = 8,
    decode_batch_size: int = 1,
    num_pages: int = 1,
    num_qo_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    page_size: int = 16,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``PODWithPagedKVCacheWrapper.run``."""
    torch.manual_seed(seed)
    q_p = torch.randn(
        prefill_len, num_qo_heads, head_dim, dtype=torch.float16, device=device
    )
    k_p = torch.randn(
        prefill_len, num_kv_heads, head_dim, dtype=torch.float16, device=device
    )
    v_p = torch.randn_like(k_p)
    q_d = torch.randn(
        decode_batch_size, num_qo_heads, head_dim, dtype=torch.float16, device=device
    )
    k_cache = torch.randn(
        decode_batch_size * num_pages,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.float16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    kv_indptr = (
        torch.arange(decode_batch_size + 1, dtype=torch.int32, device=device)
        * num_pages
    )
    kv_indices = torch.arange(
        decode_batch_size * num_pages, dtype=torch.int32, device=device
    )
    kv_last_page_len = torch.full(
        (decode_batch_size,), page_size, dtype=torch.int32, device=device
    )
    return {
        "plan": {
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "kv_last_page_len": kv_last_page_len,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "page_size": int(page_size),
            "q_data_type": torch.float16,
            "kv_data_type": torch.float16,
        },
        "run": {
            "q_p": q_p,
            "k_p": k_p,
            "v_p": v_p,
            "q_d": q_d,
            "paged_kv_cache_d": (k_cache, v_cache),
        },
    }


pod_with_paged_kv_cache_run_trace = TraceTemplate(
    op_type="pod",
    name_prefix="pod_run",
    description=(
        "PODWithPagedKVCacheWrapper.run(): Prefill-On-Decode fused attention. "
        "Takes separate prefill (q_p, k_p, v_p) + decode (q_d, "
        "paged_kv_cache_d) workloads and fuses them into a single call."
    ),
    axes=_POD_AXES,
    inputs={
        "q_p": Tensor(["prefill_len", "num_qo_heads", "head_dim"]),
        "k_p": Tensor(["prefill_len", "num_kv_heads", "head_dim"]),
        "v_p": Tensor(["prefill_len", "num_kv_heads", "head_dim"]),
        "q_d": Tensor(["decode_batch_size", "num_qo_heads", "head_dim"]),
        "paged_kv_cache_d": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            description="Paged KV cache for the decode branch.",
        ),
    },
    outputs={
        "output_p": Tensor(
            ["prefill_len", "num_qo_heads", "head_dim"], dtype_from="q_p"
        ),
        "output_d": Tensor(
            ["decode_batch_size", "num_qo_heads", "head_dim"], dtype_from="q_d"
        ),
    },
    tags=["status:verified", "stage:pod"],
    init=_pod_with_paged_kv_cache_run_init,
)


def _batch_pod_with_paged_kv_cache_run_init(
    *,
    prefill_len: int = 16,
    decode_batch_size: int = 1,
    num_pages: int = 1,
    num_qo_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    page_size: int = 16,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``BatchPODWithPagedKVCacheWrapper.run``."""
    torch.manual_seed(seed)
    q_p = torch.randn(
        prefill_len, num_qo_heads, head_dim, dtype=torch.float16, device=device
    )
    q_d = torch.randn(
        decode_batch_size, num_qo_heads, head_dim, dtype=torch.float16, device=device
    )
    k_cache_p = torch.randn(
        num_pages, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=device
    )
    v_cache_p = torch.randn_like(k_cache_p)
    k_cache_d = torch.randn(
        decode_batch_size * num_pages,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.float16,
        device=device,
    )
    v_cache_d = torch.randn_like(k_cache_d)
    qo_indptr_p = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)
    kv_indptr_p = torch.tensor([0, num_pages], dtype=torch.int32, device=device)
    kv_indices_p = torch.arange(num_pages, dtype=torch.int32, device=device)
    last_page_len_p = torch.tensor([page_size], dtype=torch.int32, device=device)
    qo_indptr_d = torch.tensor([0, decode_batch_size], dtype=torch.int32, device=device)
    kv_indptr_d = (
        torch.arange(decode_batch_size + 1, dtype=torch.int32, device=device)
        * num_pages
    )
    kv_indices_d = torch.arange(
        decode_batch_size * num_pages, dtype=torch.int32, device=device
    )
    last_page_len_d = torch.full(
        (decode_batch_size,), page_size, dtype=torch.int32, device=device
    )
    return {
        "plan": {
            "qo_indptr_p": qo_indptr_p,
            "kv_indptr_p": kv_indptr_p,
            "kv_indices_p": kv_indices_p,
            "last_page_len_p": last_page_len_p,
            "qo_indptr_d": qo_indptr_d,
            "kv_indptr_d": kv_indptr_d,
            "kv_indices_d": kv_indices_d,
            "last_page_len_d": last_page_len_d,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "page_size": int(page_size),
            "q_data_type": torch.float16,
            "kv_data_type": torch.float16,
        },
        "run": {
            "q_p": q_p,
            "paged_kv_cache_p": (k_cache_p, v_cache_p),
            "q_d": q_d,
            "paged_kv_cache_d": (k_cache_d, v_cache_d),
        },
    }


batch_pod_with_paged_kv_cache_run_trace = TraceTemplate(
    op_type="pod",
    name_prefix="batch_pod_run",
    description=(
        "BatchPODWithPagedKVCacheWrapper.run(): batched Prefill-On-Decode. "
        "Both prefill and decode use paged KV caches."
    ),
    axes=_POD_AXES,
    inputs={
        "q_p": Tensor(["prefill_len", "num_qo_heads", "head_dim"]),
        "paged_kv_cache_p": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            description="Paged KV cache for the prefill branch.",
        ),
        "q_d": Tensor(["decode_batch_size", "num_qo_heads", "head_dim"]),
        "paged_kv_cache_d": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            description="Paged KV cache for the decode branch.",
        ),
    },
    outputs={
        "output_p": Tensor(
            ["prefill_len", "num_qo_heads", "head_dim"], dtype_from="q_p"
        ),
        "output_d": Tensor(
            ["decode_batch_size", "num_qo_heads", "head_dim"], dtype_from="q_d"
        ),
    },
    tags=["status:verified", "stage:pod"],
    init=_batch_pod_with_paged_kv_cache_run_init,
)


def _block_sparse_attention_run_init(
    *,
    qo_len: int = 32,
    kv_len: int = 32,
    num_qo_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    device: str = "cuda",
    seed: int = 0,
):
    """Build NHD q/k/v inputs for block-sparse wrapper ``run`` tests."""
    torch.manual_seed(seed)
    return {
        "q": torch.randn(
            qo_len, num_qo_heads, head_dim, dtype=torch.float16, device=device
        ),
        "k": torch.randn(
            kv_len, num_kv_heads, head_dim, dtype=torch.float16, device=device
        ),
        "v": torch.randn(
            kv_len, num_kv_heads, head_dim, dtype=torch.float16, device=device
        ),
    }


cake_vsa_plan_trace = TraceTemplate(
    op_type="block_sparse_plan",
    name_prefix="cake_vsa_plan",
    description=(
        "Plan the sparse metadata and fixed execution route consumed by the "
        "Cake VSA source-level backend."
    ),
    axes={
        "qo_len": Var(description="Query sequence length."),
        "kv_len": Var(description="Key/value sequence length."),
        "q_block_size": Const(abbrev="r"),
        "kv_block_size": Const(abbrev="c"),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
    },
    inputs={
        "indptr": Tensor(["indptr_len"], dtype="int32", optional=True),
        "indices": Tensor(["nnz"], dtype="int32", optional=True),
        "block_mask": Tensor(["num_qo_heads", "qo_blocks", "kv_blocks"], optional=True),
        "kv_block_lens": Tensor(["kv_blocks"], dtype="int32", optional=True),
        "q2k_indices": Tensor(
            ["num_qo_heads", "qo_blocks", "topk"],
            dtype="int32",
            optional=True,
        ),
        "q2k_num": Tensor(["num_qo_heads", "qo_blocks"], dtype="int32", optional=True),
        "qo_len": Scalar("int32", param="M"),
        "kv_len": Scalar("int32", param="N"),
        "q_block_size": Scalar("int32", param="R"),
        "kv_block_size": Scalar("int32", param="C"),
        "num_qo_heads": Scalar("int32"),
        "num_kv_heads": Scalar("int32"),
        "head_dim": Scalar("int32"),
        "q_data_type": Scalar("dtype"),
        "sm_scale": Scalar("float32", optional=True),
        "device": Scalar("device"),
    },
    outputs={},
    constraints=[
        "qo_len % q_block_size == 0",
        "kv_len % kv_block_size == 0",
        "q_block_size == kv_block_size",
        "q_block_size in (64, 128)",
        "num_qo_heads % num_kv_heads == 0",
    ],
    tags=["status:verified", "sparse:block", "phase:plan"],
)


block_sparse_attention_run_trace = TraceTemplate(
    op_type="block_sparse",
    name_prefix="block_sparse_run",
    description=(
        "BlockSparseAttentionWrapper.run(): block-sparse attention over "
        "q/k/v with a block-level mask baked in at plan() time."
    ),
    axes={
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "qo_len": Var(description="Query sequence length."),
        "kv_len": Var(description="Key/value sequence length."),
    },
    inputs={
        "q": Tensor(["qo_len", "num_qo_heads", "head_dim"]),
        "k": Tensor(["kv_len", "num_kv_heads", "head_dim"]),
        "v": Tensor(["kv_len", "num_kv_heads", "head_dim"]),
    },
    outputs={
        "output": Tensor(["qo_len", "num_qo_heads", "head_dim"], dtype_from="q"),
    },
    tags=["status:verified", "sparse:block"],
    init=_block_sparse_attention_run_init,
)


variable_block_sparse_attention_run_trace = TraceTemplate(
    op_type="block_sparse",
    name_prefix="var_block_sparse_run",
    description=(
        "VariableBlockSparseAttentionWrapper.run(): variable-length block-"
        "sparse attention. Same q/k/v layout as block_sparse but sequence "
        "lengths vary across the batch and the block mask is per-row."
    ),
    axes={
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "qo_len": Var(description="Query sequence length (variable)."),
        "kv_len": Var(description="Key/value sequence length (variable)."),
    },
    inputs={
        "q": Tensor(["qo_len", "num_qo_heads", "head_dim"]),
        "k": Tensor(["kv_len", "num_kv_heads", "head_dim"]),
        "v": Tensor(["kv_len", "num_kv_heads", "head_dim"]),
    },
    outputs={
        "output": Tensor(["qo_len", "num_qo_heads", "head_dim"], dtype_from="q"),
    },
    tags=["status:verified", "sparse:block"],
    init=_block_sparse_attention_run_init,
)


def _multi_level_cascade_run_init(
    *,
    batch_size: int = 1,
    num_pages: int = 1,
    num_qo_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    page_size: int = 16,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``MultiLevelCascadeAttentionWrapper.run``."""
    torch.manual_seed(seed)
    q = torch.randn(
        batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_cache = torch.randn(
        batch_size * num_pages,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    kv_cache = torch.stack([k_cache, v_cache], dim=1)
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
    kv_indptr = (
        torch.arange(batch_size + 1, dtype=torch.int32, device=device) * num_pages
    )
    kv_indices = torch.arange(batch_size * num_pages, dtype=torch.int32, device=device)
    kv_last_page_len = torch.full(
        (batch_size,), page_size, dtype=torch.int32, device=device
    )
    return {
        "plan": {
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "kv_last_page_len": kv_last_page_len,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "page_size": int(page_size),
            "q_data_type": torch.bfloat16,
        },
        "run": {
            "q": q,
            "paged_kv_cache": kv_cache,
        },
    }


multi_level_cascade_run_trace = TraceTemplate(
    op_type="cascade_attention",
    name_prefix="multi_level_cascade_run",
    description=(
        "MultiLevelCascadeAttentionWrapper.run(): cascade attention across "
        "multiple shared-prefix levels. Internally merges per-level "
        "attention states with logsumexp."
    ),
    axes={
        "batch_size": Var(),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "num_pages": Var(),
        "page_size": Const(abbrev="ps"),
    },
    inputs={
        "q": Tensor(["batch_size", "num_qo_heads", "head_dim"]),
        "paged_kv_cache": Tensor(
            ["num_pages", "page_size", "num_kv_heads", "head_dim"],
            description="Paged KV cache (tuple or single tensor).",
        ),
    },
    outputs={
        "output": Tensor(["batch_size", "num_qo_heads", "head_dim"], dtype_from="q"),
    },
    tags=["status:verified", "cascade"],
    init=_multi_level_cascade_run_init,
)


@torch.no_grad()
def _batch_attention_run_reference(q, kv_cache, **_unused):
    """SDPA over q and a paged kv_cache tuple (k_cache, v_cache). Assumes
    head_dim is the last axis and each sequence's K/V is the full cache."""
    if isinstance(kv_cache, tuple):
        k_cache, v_cache = kv_cache
    else:
        k_cache = kv_cache[:, 0]
        v_cache = kv_cache[:, 1]
    num_tokens, num_qo_heads, head_dim = q.shape
    # Flatten paged cache; assume one sequence.
    k_flat = k_cache.reshape(-1, k_cache.shape[-2], head_dim).to(torch.float32)
    v_flat = v_cache.reshape(-1, v_cache.shape[-2], head_dim).to(torch.float32)
    num_kv_heads = k_flat.shape[1]
    gqa_ratio = num_qo_heads // num_kv_heads
    sm_scale = 1.0 / math.sqrt(head_dim)
    output = torch.zeros_like(q, dtype=torch.float32)
    lse = torch.full(
        (num_tokens, num_qo_heads),
        -float("inf"),
        dtype=torch.float32,
        device=q.device,
    )
    for h in range(num_qo_heads):
        kv_h = h // gqa_ratio
        logits = (q[:, h].to(torch.float32) @ k_flat[:, kv_h].T) * sm_scale
        lse[:, h] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
        attn = torch.softmax(logits, dim=-1)
        output[:, h] = attn @ v_flat[:, kv_h]
    return output.to(q.dtype), lse


@torch.no_grad()
def _pod_run_reference(q_p, k_p, v_p, q_d, paged_kv_cache_d, **_unused):
    """POD reference: independent prefill + decode attention passes."""
    p_out = _single_prefill_reference(q_p, k_p, v_p, causal=True)
    dec_kv = (
        paged_kv_cache_d
        if isinstance(paged_kv_cache_d, tuple)
        else (paged_kv_cache_d[:, 0], paged_kv_cache_d[:, 1])
    )
    d_out, _ = _batch_attention_run_reference(q_d, dec_kv)
    return p_out, d_out


@torch.no_grad()
def _batch_pod_run_reference(q_p, paged_kv_cache_p, q_d, paged_kv_cache_d, **_unused):
    """Batch POD: paged prefill + paged decode (both via batch_attention)."""
    pkv_p = (
        paged_kv_cache_p
        if isinstance(paged_kv_cache_p, tuple)
        else (paged_kv_cache_p[:, 0], paged_kv_cache_p[:, 1])
    )
    pkv_d = (
        paged_kv_cache_d
        if isinstance(paged_kv_cache_d, tuple)
        else (paged_kv_cache_d[:, 0], paged_kv_cache_d[:, 1])
    )
    p_out, _ = _batch_attention_run_reference(q_p, pkv_p)
    d_out, _ = _batch_attention_run_reference(q_d, pkv_d)
    return p_out, d_out


@torch.no_grad()
def _block_sparse_run_reference(q, k, v, **_unused):
    """Dense SDPA fallback for block-sparse attention (ignores block mask)."""
    return _single_prefill_reference(q, k, v, causal=False)


@torch.no_grad()
def _multi_level_cascade_run_reference(q, paged_kv_cache, **_unused):
    """Single-level cascade approximation: plain batched SDPA."""
    out, _ = _batch_attention_run_reference(q, paged_kv_cache)
    return out


@torch.no_grad()
def _segment_gemm_run_reference(x, weights, **_unused):
    """Batched matmul: per-segment weights applied to stacked rows. Assumes
    the caller passes a seg_indptr via kwargs; falls back to broadcasting
    the first weight if unavailable."""
    seg_indptr = _unused.get("seg_indptr")
    if seg_indptr is None:
        return torch.matmul(x.to(torch.float32), weights[0].to(torch.float32)).to(
            x.dtype
        )
    out = torch.zeros(
        (x.shape[0], weights.shape[-1]),
        dtype=torch.float32,
        device=x.device,
    )
    for i in range(weights.shape[0]):
        start = int(seg_indptr[i].item())
        end = int(seg_indptr[i + 1].item())
        out[start:end] = x[start:end].to(torch.float32) @ weights[i].to(torch.float32)
    return out.to(x.dtype)


# Attach references to the templates declared above.
batch_attention_run_trace.reference = _batch_attention_run_reference
pod_with_paged_kv_cache_run_trace.reference = _pod_run_reference
batch_pod_with_paged_kv_cache_run_trace.reference = _batch_pod_run_reference
block_sparse_attention_run_trace.reference = _block_sparse_run_reference
variable_block_sparse_attention_run_trace.reference = _block_sparse_run_reference
multi_level_cascade_run_trace.reference = _multi_level_cascade_run_reference


segment_gemm_run_trace = TraceTemplate(
    op_type="segment_gemm",
    name_prefix="segment_gemm_run",
    description=(
        "SegmentGEMMWrapper.run(): variable-size batched GEMM over "
        "concatenated row segments. x is a ragged stack of per-segment "
        "inputs; weights may be shared or per-segment."
    ),
    axes={
        "total_rows": Var(description="Total rows across all segments."),
        "K": Const(abbrev="k"),
        "N": Const(abbrev="n"),
        "batch_size": Var(description="Number of segments."),
    },
    inputs={
        "x": Tensor(
            ["total_rows", "K"],
            description="Stacked segment inputs, row-concatenated.",
        ),
        "weights": Tensor(
            ["batch_size", "K", "N"],
            description="Per-segment weight tensors (may be shared across segments).",
        ),
    },
    outputs={
        "output": Tensor(["total_rows", "N"], dtype_from="x"),
    },
    tags=["status:verified"],
)
segment_gemm_run_trace.reference = _segment_gemm_run_reference


def _segment_gemm_run_init(
    *,
    total_rows: int = 64,
    batch_size: int = 2,
    K: int = 32,
    N: int = 16,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``SegmentGEMMWrapper.run``."""
    torch.manual_seed(seed)
    x = torch.randn(total_rows, K, dtype=torch.float16, device=device)
    weights = torch.randn(batch_size, K, N, dtype=torch.float16, device=device)
    base = total_rows // max(1, batch_size)
    rem = total_rows % max(1, batch_size)
    seg_lens_cpu = [base + (1 if i < rem else 0) for i in range(batch_size)]
    seg_lens = torch.tensor(seg_lens_cpu, dtype=torch.int64, device=device)
    seg_indptr = torch.zeros(batch_size + 1, dtype=torch.int64, device=device)
    seg_indptr[1:] = torch.cumsum(seg_lens, dim=0)
    return {
        "x": x,
        "weights": weights,
        "seg_lens": seg_lens,
        "seg_indptr": seg_indptr,
    }


segment_gemm_run_trace.init = _segment_gemm_run_init


# ── CuteDSL MLA paged decode wrapper (.run) ──────────────────────────────────


@torch.no_grad()
def _cute_dsl_batch_mla_run_reference(
    q,
    kv_cache,
    block_tables,
    seq_lens,
    max_seq_len,
    softmax_scale,
    output_scale: float = 1.0,
    out=None,
    **_unused,
):
    """Reference for CuteDslBatchMLAPagedAttentionWrapper.run.

    Same MLA decode math as ``trtllm_batch_decode_with_kv_cache_mla``: Q is
    [B, q_len, H, D_qk] with D_qk = kv_lora_rank + qk_rope_head_dim; the
    paged kv_cache stores [ckv ‖ kpe]. Output dim equals kv_lora_rank.
    Assumes DeepSeek-V3 default kv_rope_head_dim=64.
    """
    B, q_len, H, D_qk = q.shape
    if kv_cache.dim() == 4:
        kv_cache = kv_cache.squeeze(1)
    page_size = kv_cache.shape[1]
    kv_lora_rank = D_qk - 64
    out_shape = (B, q_len, H, kv_lora_rank)
    output = torch.zeros(out_shape, dtype=q.dtype, device=q.device)
    s = float(softmax_scale)
    s2 = float(output_scale)
    for b in range(B):
        kv_len = int(seq_lens[b].item())
        n_pages = (kv_len + page_size - 1) // page_size
        pages = block_tables[b, :n_pages].to(torch.long)
        flat = kv_cache[pages].reshape(-1, D_qk)[:kv_len].to(torch.float32)
        Kn = flat[:, :kv_lora_rank]
        Kp = flat[:, kv_lora_rank:]
        for t in range(q_len):
            qq = q[b, t].to(torch.float32)
            Qn = qq[:, :kv_lora_rank]
            Qp = qq[:, kv_lora_rank:]
            logits = (Qn @ Kn.T + Qp @ Kp.T) * s
            attn = torch.softmax(logits, dim=-1)
            output[b, t] = (attn @ Kn * s2).to(q.dtype)
    if out is not None:
        out.copy_(output)
    return output


cute_dsl_batch_mla_run_trace = TraceTemplate(
    op_type="mla_paged",
    name_prefix="cute_dsl_batch_mla_run",
    description=(
        "CuteDSL CuteDslBatchMLAPagedAttentionWrapper.run: alternative-"
        "backend MLA decode with the same math as trtllm_batch_decode_mla "
        "but with the CuteDSL kernel signature (q/softmax_scale/output_scale)."
    ),
    axes={
        "batch_size": Var(),
        "q_len_per_request": Var(),
        "num_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "kv_lora_rank": Var(description="head_dim_qk - qk_rope_head_dim."),
        "num_pages": Var(),
        "page_size": Const(abbrev="ps"),
        "max_pages_per_seq": Var(),
    },
    inputs={
        "q": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "head_dim_qk"],
        ),
        "kv_cache": Tensor(["num_pages", "page_size", "head_dim_qk"]),
        "block_tables": Tensor(["batch_size", "max_pages_per_seq"], dtype="int32"),
        "seq_lens": Tensor(["batch_size"], dtype="int32"),
        "max_seq_len": Scalar("int32"),
        "softmax_scale": Scalar("float32"),
        "output_scale": Scalar("float32", optional=True),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "kv_lora_rank"],
            dtype_from="q",
        ),
    },
    tags=["status:verified", "stage:decode", "backend:cute-dsl", "mla"],
    reference=_cute_dsl_batch_mla_run_reference,
)


# ── CuteDSL ragged batch prefill wrapper (.run) ──────────────────────────────


@torch.no_grad()
def _cute_dsl_batch_prefill_run_reference(q, k, v, out=None, **_unused):
    """Reference for CuteDslBatchPrefillWrapper.run: causal SDPA on ragged
    [total_q, H, D] / [total_kv, H, D] tensors. Indptr is baked into plan().
    Treats the whole tensor as a single sequence (matches the wrapper's
    single-batch single-request use).
    """
    head_dim = q.shape[-1]
    sm_scale = 1.0 / math.sqrt(head_dim)
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    output = torch.zeros_like(q, dtype=torch.float32)
    H = q.shape[-2]
    qo_len = q.shape[0]
    kv_len = k.shape[0]
    delta = kv_len - qo_len
    for h in range(H):
        logits = (qf[:, h] @ kf[:, h].T) * sm_scale
        mask = torch.full_like(logits, float("-inf"))
        for i in range(qo_len):
            mask[i, : i + 1 + max(0, delta)] = 0.0
        logits = logits + mask
        attn = torch.softmax(logits, dim=-1)
        output[:, h] = attn @ vf[:, h]
    output_q = output.to(q.dtype)
    if out is not None:
        out.copy_(output_q)
    return output_q


cute_dsl_batch_prefill_run_trace = TraceTemplate(
    op_type="gqa_ragged",
    name_prefix="cute_dsl_batch_prefill_run",
    description=(
        "CuteDSL CuteDslBatchPrefillWrapper.run: ragged batch prefill "
        "(separate q/k/v) with indptr baked into plan(). Same SDPA math "
        "as the FA2 / FA3 batch prefill wrappers."
    ),
    axes={
        "total_q_len": Var(),
        "total_kv_len": Var(),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d"),
    },
    inputs={
        "q": Tensor(["total_q_len", "num_heads", "head_dim"]),
        "k": Tensor(["total_kv_len", "num_heads", "head_dim"]),
        "v": Tensor(["total_kv_len", "num_heads", "head_dim"]),
    },
    outputs={
        "output": Tensor(["total_q_len", "num_heads", "head_dim"], dtype_from="q"),
    },
    tags=["status:verified", "stage:prefill", "backend:cute-dsl"],
    reference=_cute_dsl_batch_prefill_run_reference,
)
