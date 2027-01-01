# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Trace contracts for packed QSA forward and QSA sparse paged attention."""

from copy import deepcopy
from typing import Any, cast

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


qsa_fused_scorer_topk_trace = TraceTemplate(
    op_type="qsa_fused_scorer_topk",
    description="FP32 GQA scoring and stable per-query token selection over paged keys.",
    axes={
        "num_tokens": Var(),
        "num_pages": Var(),
        "num_entries": Var(),
        "indptr_len": Var(),
        "num_blocks": Var(),
        "num_q_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="ps"),
        "top_k": Const(abbrev="k", extract=lambda kw: kw["top_k"]),
    },
    inputs={
        "q": Tensor(["num_tokens", "num_q_heads", "head_dim"]),
        "k_cache": Tensor(["num_pages", "page_size", "num_kv_heads", "head_dim"]),
        "kv_page_indices": Tensor(["num_entries"], dtype="int32"),
        "kv_indptr": Tensor(["indptr_len"], dtype="int32"),
        "seq_lens": Tensor(["num_tokens"], dtype="int32"),
        "top_k": Scalar("int32"),
        "token_to_req": Tensor(["num_tokens"], dtype="int32", optional=True),
        "reduction": Scalar("string", optional=True),
        "return_bitmap": Scalar("bool", optional=True),
        "blk_base": Tensor(["num_tokens"], dtype="int32", optional=True),
        "num_blocks": Scalar("int32", optional=True),
        "validate_metadata": Scalar("bool", optional=True),
    },
    outputs={
        "indices": Tensor(["num_tokens", "top_k"], dtype="int32"),
        "sel_blocks": Tensor(
            ["num_tokens", "num_blocks"], dtype="uint8", optional=True
        ),
    },
)


class _QSAForwardTraceTemplate(TraceTemplate):
    return_outputs = ("out", "out_fp32", "lse")


_qsa_forward_outputs: dict[str, Tensor | Scalar] = {
    "out": Tensor(["num_tokens", "num_q_heads", "head_dim"], dtype="bfloat16"),
    "out_fp32": Tensor(
        ["num_tokens", "num_q_heads", "head_dim"], dtype="float32", optional=True
    ),
    "lse": Tensor(["num_q_heads", "num_tokens"], dtype="float32"),
}

qsa_forward_trace = _QSAForwardTraceTemplate(
    op_type="qsa_forward",
    description="Packed BF16 QSA forward with four-token block selection.",
    axes={
        "num_tokens": Var(),
        "num_blocks": Var(),
        "num_q_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
    },
    inputs={
        "q": Tensor(["num_tokens", "num_q_heads", "head_dim"], dtype="bfloat16"),
        "k": Tensor(["num_tokens", "num_kv_heads", "head_dim"], dtype="bfloat16"),
        "v": Tensor(["num_tokens", "num_kv_heads", "head_dim"], dtype="bfloat16"),
        "sel_blocks": Tensor(["num_tokens", "num_blocks"], dtype="uint8"),
        "lo": Tensor(["num_tokens"], dtype="int32"),
        "hi": Tensor(["num_tokens"], dtype="int32"),
        "blk_base": Tensor(["num_tokens"], dtype="int32"),
        "tok_base": Tensor(["num_tokens"], dtype="int32"),
        "block_first": Tensor(["num_blocks"], dtype="int32"),
        "block_last": Tensor(["num_blocks"], dtype="int32"),
        "scale": Scalar("float32"),
        "block_size": Scalar("int32"),
    },
    outputs=_qsa_forward_outputs,
)

qsa_indexed_forward_trace = _QSAForwardTraceTemplate(
    op_type="qsa_indexed_forward",
    description="Packed BF16 QSA forward with caller-selected causal token IDs.",
    axes={
        "num_tokens": Var(),
        "selection_width": Var(),
        "num_q_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
    },
    inputs={
        "q": Tensor(["num_tokens", "num_q_heads", "head_dim"], dtype="bfloat16"),
        "k": Tensor(["num_tokens", "num_kv_heads", "head_dim"], dtype="bfloat16"),
        "v": Tensor(["num_tokens", "num_kv_heads", "head_dim"], dtype="bfloat16"),
        "indices": Tensor(["num_tokens", "selection_width"], dtype="int32"),
        "scale": Scalar("float32"),
    },
    outputs=_qsa_forward_outputs,
)

_qsa_sparse_paged_attention_nvfp4_trace = TraceTemplate(
    op_type="qsa_sparse_paged_attention",
    name_prefix="qsa_sparse_paged_attention_nvfp4",
    description=(
        "Gated sparse paged GQA attention over an NVFP4 KV cache with logical token "
        "selections (vLLM Qwen QSA contract)."
    ),
    axes={
        "num_rows": Var(),
        "num_blocks": Var(),
        "num_requests": Var(),
        "max_blocks": Var(),
        "index_cols": Var(),
        "num_qo_heads": Const(abbrev="h"),
        "num_kv_heads": Const(abbrev="kv"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="ps"),
        "cache_dim": Const(abbrev=""),
        "num_scales": Const(
            abbrev="",
            extract=lambda kw: (
                kw["k_sf"].shape[-1] if kw.get("k_sf") is not None else None
            ),
        ),
    },
    inputs={
        "q": Tensor(["num_rows", "num_qo_heads", "head_dim"]),
        "k_cache": Tensor(["num_blocks", "page_size", "num_kv_heads", "cache_dim"]),
        "v_cache": Tensor(["num_blocks", "page_size", "num_kv_heads", "cache_dim"]),
        "logical_indices": Tensor(["num_rows", "index_cols"]),
        "block_table": Tensor(["num_requests", "max_blocks"]),
        "token_to_req": Tensor(["num_rows"]),
        "use_prefill_config": Scalar("bool"),
        "k_scale": Scalar("float32", optional=True),
        "v_scale": Scalar("float32", optional=True),
        "output_gate": Tensor(["num_rows", "num_qo_heads", "head_dim"]),
        "k_sf": Tensor(
            ["num_blocks", "page_size", "num_kv_heads", "num_scales"], optional=True
        ),
        "v_sf": Tensor(
            ["num_blocks", "page_size", "num_kv_heads", "num_scales"], optional=True
        ),
        "sm_scale": Scalar("float32", optional=True),
        "backend": Scalar("string", optional=True),
    },
    outputs={
        "out": Tensor(["num_rows", "num_qo_heads", "head_dim"], dtype="bfloat16"),
    },
)

# One definition per cache format: the formats run different kernels and the FP8
# and BF16 axes are otherwise identical, up to the optional inputs set below.
_qsa_sparse_paged_attention_fp8_trace = deepcopy(
    _qsa_sparse_paged_attention_nvfp4_trace
)
_qsa_sparse_paged_attention_fp8_trace.name_prefix = "qsa_sparse_paged_attention_fp8"
_qsa_sparse_paged_attention_fp8_trace.description = (
    "Gated sparse paged GQA attention over an FP8 (e4m3) KV cache with logical token "
    "selections (vLLM Qwen QSA contract)."
)
_qsa_sparse_paged_attention_fp8_trace.axes.pop("num_scales", None)
_qsa_sparse_paged_attention_fp8_trace.inputs.pop("k_sf", None)
_qsa_sparse_paged_attention_fp8_trace.inputs.pop("v_sf", None)

_qsa_sparse_paged_attention_fp8_row_scaled_trace = deepcopy(
    _qsa_sparse_paged_attention_fp8_trace
)
_qsa_sparse_paged_attention_fp8_row_scaled_trace.name_prefix = (
    "qsa_sparse_paged_attention_fp8_row_scaled"
)
_qsa_sparse_paged_attention_fp8_row_scaled_trace.description = (
    "Ungated sparse paged GQA attention over an FP8 (e4m3) KV cache with per-row FP32 "
    "scales kv_row_scales (the fp8_ds_mla row) and logical token selections."
)
_qsa_sparse_paged_attention_fp8_row_scaled_trace.axes["num_row_scales"] = Const(
    abbrev="",
    extract=lambda kw: (
        kw["kv_row_scales"].shape[-1] if kw.get("kv_row_scales") is not None else None
    ),
)
_qsa_sparse_paged_attention_fp8_row_scaled_trace.inputs.pop("output_gate", None)
_qsa_sparse_paged_attention_fp8_row_scaled_trace.inputs["kv_row_scales"] = Tensor(
    ["num_blocks", "page_size", "num_kv_heads", "num_row_scales"], dtype="float32"
)

_qsa_sparse_paged_attention_bf16_trace = deepcopy(
    _qsa_sparse_paged_attention_nvfp4_trace
)
_qsa_sparse_paged_attention_bf16_trace.name_prefix = "qsa_sparse_paged_attention_bf16"
_qsa_sparse_paged_attention_bf16_trace.description = (
    "Sparse paged GQA attention over a BF16 KV cache with logical token "
    "selections (vLLM Qwen QSA contract); the output gate is optional."
)
_qsa_sparse_paged_attention_bf16_trace.axes.pop("num_scales", None)
_qsa_sparse_paged_attention_bf16_trace.inputs.pop("k_sf", None)
_qsa_sparse_paged_attention_bf16_trace.inputs.pop("v_sf", None)
# A BF16 cache may omit the output gate (an FP8 cache with kv_row_scales uses its own template).
_qsa_sparse_paged_attention_bf16_trace.inputs["output_gate"] = Tensor(
    ["num_rows", "num_qo_heads", "head_dim"], dtype="bfloat16", optional=True
)
_QSA_SPARSE_PAGED_ATTENTION_TRACES = {
    torch.uint8: _qsa_sparse_paged_attention_nvfp4_trace,
    torch.float8_e4m3fn: _qsa_sparse_paged_attention_fp8_trace,
    torch.bfloat16: _qsa_sparse_paged_attention_bf16_trace,
}
_QSA_SPARSE_PAGED_ATTENTION_ALL_TEMPLATES = (
    _qsa_sparse_paged_attention_nvfp4_trace,
    _qsa_sparse_paged_attention_fp8_trace,
    _qsa_sparse_paged_attention_fp8_row_scaled_trace,
    _qsa_sparse_paged_attention_bf16_trace,
)


def qsa_sparse_paged_attention_trace(**kwargs):
    k_cache = kwargs.get("k_cache")
    dtype = getattr(k_cache, "dtype", None)
    if dtype == torch.float8_e4m3fn and kwargs.get("kv_row_scales") is not None:
        return _qsa_sparse_paged_attention_fp8_row_scaled_trace
    return _QSA_SPARSE_PAGED_ATTENTION_TRACES.get(dtype)


cast(
    Any, qsa_sparse_paged_attention_trace
).templates = _QSA_SPARSE_PAGED_ATTENTION_ALL_TEMPLATES
