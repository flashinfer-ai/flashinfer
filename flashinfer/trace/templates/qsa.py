# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Trace contracts for packed QSA forward, sparse paged attention and indexer logits."""

from typing import Any, cast

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


qsa_forward_trace = TraceTemplate(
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
    outputs={
        "out": Tensor(["num_tokens", "num_q_heads", "head_dim"], dtype="bfloat16"),
        "out_fp32": Tensor(["num_tokens", "num_q_heads", "head_dim"], dtype="float32"),
        "lse": Tensor(["num_q_heads", "num_tokens"], dtype="float32"),
    },
)

qsa_indexed_forward_trace = TraceTemplate(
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
    outputs={
        "out": Tensor(["num_tokens", "num_q_heads", "head_dim"], dtype="bfloat16"),
        "out_fp32": Tensor(["num_tokens", "num_q_heads", "head_dim"], dtype="float32"),
        "lse": Tensor(["num_q_heads", "num_tokens"], dtype="float32"),
    },
)


def _qsa_sparse_paged_attention_trace_template(
    *,
    nvfp4: bool,
    pth: bool = False,
    name_prefix: str,
    description: str,
    include_backend: bool = True,
) -> TraceTemplate:
    axes: dict[str, Var | Const] = {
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
    }
    if nvfp4:
        axes["num_scales"] = Const(
            abbrev="",
            extract=lambda kw: (
                kw["k_sf"].shape[-1] if kw.get("k_sf") is not None else None
            ),
        )
    inputs: dict[str, Tensor | Scalar] = {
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
    }
    if nvfp4:
        inputs["k_sf"] = Tensor(
            ["num_blocks", "page_size", "num_kv_heads", "num_scales"], optional=True
        )
        inputs["v_sf"] = Tensor(
            ["num_blocks", "page_size", "num_kv_heads", "num_scales"], optional=True
        )
    elif pth:
        inputs["k_sf"] = Tensor(
            ["num_blocks", "page_size", "num_kv_heads"],
            dtype="float32",
            optional=True,
        )
        inputs["v_sf"] = Tensor(
            ["num_blocks", "page_size", "num_kv_heads"],
            dtype="float32",
            optional=True,
        )
    if include_backend:
        inputs["backend"] = Scalar("string", optional=True)
    return TraceTemplate(
        op_type="qsa_sparse_paged_attention",
        name_prefix=name_prefix,
        description=description,
        axes=axes,
        inputs=inputs,
        outputs={
            "out": Tensor(
                ["num_rows", "num_qo_heads", "head_dim"], dtype_from="output_gate"
            ),
        },
    )


# One definition per cache format: NVFP4 carries 4D block scales, FP8 optionally
# carries 3D per-token-head scales; the FP16 and BF16 axes are otherwise identical.
_qsa_sparse_paged_attention_nvfp4_trace = _qsa_sparse_paged_attention_trace_template(
    nvfp4=True,
    name_prefix="qsa_sparse_paged_attention_nvfp4",
    description=(
        "Gated sparse paged GQA attention over an NVFP4 KV cache with logical token "
        "selections (vLLM Qwen QSA contract)."
    ),
)
_qsa_sparse_paged_attention_fp8_trace = _qsa_sparse_paged_attention_trace_template(
    nvfp4=False,
    pth=True,
    name_prefix="qsa_sparse_paged_attention_fp8",
    description=(
        "Gated sparse paged GQA attention over an FP8 (e4m3) KV cache with logical token "
        "selections (vLLM Qwen QSA contract)."
    ),
)
_qsa_sparse_paged_attention_bf16_trace = _qsa_sparse_paged_attention_trace_template(
    nvfp4=False,
    name_prefix="qsa_sparse_paged_attention_bf16",
    description=(
        "Gated sparse paged GQA attention over a BF16 KV cache with logical token "
        "selections (vLLM Qwen QSA contract)."
    ),
)
_qsa_sparse_paged_attention_fp16_trace = _qsa_sparse_paged_attention_trace_template(
    nvfp4=False,
    name_prefix="qsa_sparse_paged_attention_fp16",
    description=(
        "Gated sparse paged GQA attention over an FP16 KV cache with logical token "
        "selections (vLLM Qwen QSA contract)."
    ),
)
_QSA_SPARSE_PAGED_ATTENTION_TRACES = {
    torch.uint8: _qsa_sparse_paged_attention_nvfp4_trace,
    torch.float8_e4m3fn: _qsa_sparse_paged_attention_fp8_trace,
    torch.bfloat16: _qsa_sparse_paged_attention_bf16_trace,
    torch.float16: _qsa_sparse_paged_attention_fp16_trace,
}


def qsa_sparse_paged_attention_trace(**kwargs):
    k_cache = kwargs.get("k_cache")
    return _QSA_SPARSE_PAGED_ATTENTION_TRACES.get(getattr(k_cache, "dtype", None))


cast(Any, qsa_sparse_paged_attention_trace).templates = tuple(
    _QSA_SPARSE_PAGED_ATTENTION_TRACES.values()
)

_QSA_NATIVE_SPARSE_PAGED_ATTENTION_TRACES = {
    cache_dtype: _qsa_sparse_paged_attention_trace_template(
        nvfp4=False,
        pth=cache_dtype == torch.float8_e4m3fn,
        name_prefix=prefix,
        description=description,
        include_backend=False,
    )
    for cache_dtype, prefix, description in (
        (
            torch.float8_e4m3fn,
            "qsa_native_sparse_paged_attention_fp8",
            "QSA native gated sparse paged GQA attention over an FP8 (e4m3) KV cache "
            "with logical token selections.",
        ),
        (
            torch.bfloat16,
            "qsa_native_sparse_paged_attention_bf16",
            "QSA native gated sparse paged GQA attention over a BF16 KV cache with "
            "logical token selections.",
        ),
        (
            torch.float16,
            "qsa_native_sparse_paged_attention_fp16",
            "QSA native gated sparse paged GQA attention over an FP16 KV cache with "
            "logical token selections.",
        ),
    )
}


def qsa_native_sparse_paged_attention_trace(**kwargs):
    k_cache = kwargs.get("k_cache")
    return _QSA_NATIVE_SPARSE_PAGED_ATTENTION_TRACES.get(
        getattr(k_cache, "dtype", None)
    )


cast(Any, qsa_native_sparse_paged_attention_trace).templates = tuple(
    _QSA_NATIVE_SPARSE_PAGED_ATTENTION_TRACES.values()
)

qsa_paged_mqa_logits_trace = TraceTemplate(
    op_type="paged_mqa_logits",
    name_prefix="qsa_paged_mqa_logits",
    description=(
        "QSA native paged MQA indexer logits: sum_h relu(q . k) over a paged "
        "KV cache for contiguous decode query rows."
    ),
    axes={
        "num_rows": Var(),
        "num_blocks": Var(),
        "num_requests": Var(),
        "table_width": Var(),
        "logits_width": Var(),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="ps"),
        "num_kv_heads": Const(abbrev="kv"),
    },
    inputs={
        "q": Tensor(["num_rows", "num_heads", "head_dim"]),
        "k_cache": Tensor(["num_blocks", "page_size", "num_kv_heads", "head_dim"]),
        "page_table": Tensor(["num_requests", "table_width"], dtype="int32"),
        "visible_blocks": Tensor(["num_rows"], dtype="int32"),
        "logits": Tensor(["num_rows", "logits_width"], dtype="float32"),
        "decode_query_len": Scalar("int32"),
    },
    outputs={
        "logits_out": Tensor(
            ["num_rows", "logits_width"], dtype="float32", param="logits"
        ),
    },
    constraints=[
        "decode_query_len >= 1",
        "num_rows == decode_query_len * num_requests",
        "num_rows > 0",
        "num_blocks >= 1",
        "num_requests > 0",
        "table_width > 0",
        "logits_width >= table_width * page_size",
        "logits_width > 0",
        "num_heads >= 1",
        "num_heads <= 8",
        "head_dim == 128",
        "num_kv_heads == 1",
    ],
)

qsa_paged_mqa_prefill_logits_trace = TraceTemplate(
    op_type="paged_mqa_logits",
    name_prefix="qsa_paged_mqa_prefill_logits",
    description=(
        "QSA native packed-prefill paged MQA indexer logits: sum_h relu(q . k) "
        "over a paged KV cache for a chunk of packed query rows."
    ),
    axes={
        "num_rows": Var(),
        "num_blocks": Var(),
        "num_requests": Var(),
        "query_start_loc_len": Var(),
        "table_width": Var(),
        "num_queries": Var(),
        "logits_width": Var(),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(abbrev="d"),
        "page_size": Const(abbrev="ps"),
        "num_kv_heads": Const(abbrev="kv"),
    },
    inputs={
        "q": Tensor(["num_rows", "num_heads", "head_dim"]),
        "k_cache": Tensor(["num_blocks", "page_size", "num_kv_heads", "head_dim"]),
        "page_table": Tensor(["num_requests", "table_width"], dtype="int32"),
        "query_start_loc": Tensor(["query_start_loc_len"], dtype="int32"),
        "visible_blocks": Tensor(["num_rows"], dtype="int32"),
        "logits": Tensor(["num_queries", "logits_width"], dtype="float32"),
        "max_query_len": Scalar("int32"),
        "query_offset": Scalar("int32"),
        "num_queries": Scalar("int32"),
    },
    outputs={
        "logits_out": Tensor(
            ["num_queries", "logits_width"], dtype="float32", param="logits"
        ),
    },
    constraints=[
        "query_start_loc_len == num_requests + 1",
        "num_blocks >= 1",
        "num_requests > 0",
        "table_width > 0",
        "max_query_len >= 1",
        "query_offset >= 0",
        "num_queries >= 0",
        "query_offset + num_queries <= num_rows",
        "logits_width > 0",
        "num_heads >= 1",
        "num_heads <= 8",
        "head_dim == 128",
        "num_kv_heads == 1",
    ],
)
