# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.

"""TraceTemplates of the SDSA (Simplified DSA) APIs in :mod:`flashinfer.sdsa`."""

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


def _core_attention_fp8_init(
    *,
    rows: int,
    heads: int,
    requests: int,
    blocks: int,
    pages: int,
    workspace_bytes: int,
    top_k: int = 2048,
    device: str = "cuda",
    seed: int = 0,
):
    torch.manual_seed(seed)
    positions = torch.arange(top_k, device=device, dtype=torch.int32).repeat(rows, 1)
    positions[:, blocks * 64 :] = -1
    block_table = torch.arange(requests * blocks, device=device, dtype=torch.int32)
    return {
        "query": torch.randn(rows, heads, 256, device=device).to(torch.float8_e4m3fn),
        "kv_cache": torch.randn(pages, 64, 512, device=device).to(torch.float8_e4m3fn),
        "positions": positions,
        "block_table": block_table.remainder(pages).view(requests, blocks),
        "workspace_buffer": torch.zeros(
            workspace_bytes, device=device, dtype=torch.uint8
        ),
        "bmm1_scale": 1 / 16,
        "bmm2_scale": 1.0,
    }


_core_attention_fp8_init._trace_init_const_axes = ("top_k",)  # type: ignore[attr-defined]


core_attention_fp8_trace = TraceTemplate(
    op_type="sdsa_core_attention_fp8",
    description="SDSA core attention over selected keys in a paged FP8 KV cache.",
    axes={
        "rows": Var(description="Query rows."),
        "heads": Var(description="Query heads per row."),
        "requests": Var(description="Block-table rows."),
        "blocks": Var(description="Cache pages per request."),
        "pages": Var(description="KV cache pages."),
        "head_dim": Const(value=256, description="Values per head."),
        "page_size": Const(value=64, description="Tokens per cache page."),
        "kv_dim": Const(value=512, description="K values followed by V values."),
        "top_k": Const(description="Selected key positions per row."),
        "workspace_bytes": Var(description="Bytes of workspace."),
    },
    inputs={
        "query": Tensor(["rows", "heads", "head_dim"]),
        "kv_cache": Tensor(["pages", "page_size", "kv_dim"]),
        "positions": Tensor(["rows", "top_k"]),
        "block_table": Tensor(["requests", "blocks"]),
        "workspace_buffer": Tensor(["workspace_bytes"]),
        "bmm1_scale": Scalar("float32"),
        "bmm2_scale": Scalar("float32", optional=True),
    },
    outputs={"out": Tensor(["rows", "heads", "head_dim"], dtype="bfloat16")},
    tags=["arch:sm90"],
    constraints=["rows % requests == 0"],
    init=_core_attention_fp8_init,
)

indexer_scores_trace = TraceTemplate(
    op_type="sdsa_indexer_scores",
    description=(
        "Single-head paged MQA logits: FP32 dot products of query rows with their "
        "request's paged BF16, FP8 or NVFP4 keys (no head weights or ReLU). SM100/SM103."
    ),
    axes={
        "rows": Var(description="Query rows, 1 to 8 per request group."),
        "groups": Var(description="Groups of query rows, one request each."),
        "requests": Var(description="Block-table rows."),
        "pages": Var(description="Key cache pages."),
        "blocks": Var(description="64-key blocks per request."),
        "max_context": Var(description="Score columns: the context capacity."),
        "page_size": Const(description="Keys per page."),
        "dim": Const(
            description="Elements per key: 128 BF16 or FP8, or 64 NVFP4 bytes."
        ),
        "scales": Var(description="NVFP4's E4M3 scales per key, one per 16 values."),
    },
    inputs={
        "query": Tensor(["rows", "dim"]),
        "key_cache": Tensor(["pages", "page_size", "dim"]),
        "block_table": Tensor(["requests", "blocks"]),
        "context_lengths": Tensor(["groups"]),
        "requests": Tensor(["groups"]),
        "scores": Tensor(["rows", "max_context"]),
        "query_scales": Tensor(["rows", "scales"], optional=True),
        "key_scales": Tensor(["pages", "page_size", "scales"], optional=True),
    },
    outputs={
        "scores": Tensor(["rows", "max_context"], dtype="float32", param="scores")
    },
    tags=["arch:sm100", "arch:sm103"],
)


indexer_threshold_select_trace = TraceTemplate(
    op_type="sdsa_indexer_threshold_select",
    description=(
        "Keys of each query row's request scoring above the row's threshold, with "
        "one query head over paged BF16, FP8 or NVFP4 keys, written as (key, score) "
        "candidate and tie slots. SM100/SM103."
    ),
    axes={
        "rows": Var(description="Query rows, 128 per tile."),
        "tiles": Var(description="Query tiles, one request each."),
        "requests": Var(description="Block-table rows."),
        "pages": Var(description="Key cache pages."),
        "blocks": Var(description="64-key blocks per request."),
        "page_size": Const(description="Keys per page."),
        "dim": Const(
            description="Elements per key: 128 BF16 or FP8, or 64 NVFP4 bytes."
        ),
        "scales": Var(description="NVFP4's E4M3 scales per key, one per 16 values."),
        "slots": Var(description="Tie slots, then candidate slots."),
        "counters": Const(description="Candidate and tie counts."),
        "pair": Const(description="Key index and score bits."),
        "range": Var(description="A row's first and past-last Top-K slot."),
    },
    inputs={
        "query": Tensor(["rows", "dim"]),
        "key_cache": Tensor(["pages", "page_size", "dim"]),
        "row_ends": Tensor(["rows"]),
        "tile_requests": Tensor(["tiles"]),
        "block_table": Tensor(["requests", "blocks"]),
        "thresholds": Tensor(["rows"]),
        "counters": Tensor(["rows", "counters"]),
        "candidates": Tensor(["rows", "slots", "pair"]),
        "max_context": Scalar("int32"),
        "top_k": Scalar("int32"),
        "query_scales": Tensor(["rows", "scales"], optional=True),
        "key_scales": Tensor(["pages", "page_size", "scales"], optional=True),
        "arrivals": Tensor(["tiles"], optional=True),
        "ranges": Tensor(["range", "rows"], optional=True),
    },
    outputs={
        "thresholds": Tensor(["rows"], dtype="float32", param="thresholds"),
        "ranges": Tensor(
            ["range", "rows"], dtype="int32", param="ranges", optional=True
        ),
        "counters": Tensor(["rows", "counters"], dtype="int32", param="counters"),
        "candidates": Tensor(
            ["rows", "slots", "pair"], dtype="int32", param="candidates"
        ),
    },
    constraints=["rows == 128 * tiles"],
    tags=["arch:sm100", "arch:sm103"],
)

quantize_write_index_qk_nvfp4_trace = TraceTemplate(
    op_type="sdsa_quantize_write_index_qk_nvfp4",
    description=(
        "Indexer keys and queries quantized to NVFP4 (E4M3 scale per 16 values) in "
        "one launch: keys at their slots of a 64-key paged cache, queries at their "
        "rows."
    ),
    axes={
        "tokens": Var(description="Keys to write."),
        "queries": Var(description="Queries to write."),
        "dim": Const(description="Key and query dimension."),
        "slots": Var(description="Slot mapping entries, one or more per key."),
        "query_slots": Var(description="Query row entries, one or more per query."),
        "pages": Var(description="Key cache pages."),
        "rows": Var(description="Packed query rows."),
        "page_size": Const(description="Keys per page."),
        "packed_dim": Const(description="Packed NVFP4 bytes per key or query."),
        "scales": Const(description="E4M3 scales per key or query, one per 16 values."),
    },
    inputs={
        "key": Tensor(["tokens", "dim"]),
        "slots": Tensor(["slots"]),
        "query": Tensor(["queries", "dim"]),
        "query_rows": Tensor(["query_slots"]),
        "key_cache": Tensor(["pages", "page_size", "packed_dim"]),
        "key_scales": Tensor(["pages", "page_size", "scales"]),
        "packed_query": Tensor(["rows", "packed_dim"]),
        "query_scales": Tensor(["rows", "scales"]),
    },
    outputs={
        "key_cache": Tensor(
            ["pages", "page_size", "packed_dim"], dtype="uint8", param="key_cache"
        ),
        "key_scales": Tensor(
            ["pages", "page_size", "scales"],
            dtype_from="key_scales",
            dtype="float8_e4m3fn",
            param="key_scales",
        ),
        "packed_query": Tensor(
            ["rows", "packed_dim"], dtype="uint8", param="packed_query"
        ),
        "query_scales": Tensor(
            ["rows", "scales"],
            dtype_from="query_scales",
            dtype="float8_e4m3fn",
            param="query_scales",
        ),
    },
    tags=["arch:sm100", "arch:sm103"],
)


gather_key_sample_trace = TraceTemplate(
    op_type="sdsa_gather_key_sample",
    description=(
        "A strided random sample of each request's paged BF16, FP8 or NVFP4 keys, "
        "copied into dense sample rows."
    ),
    axes={
        "pages": Var(description="Key cache pages."),
        "page_size": Const(description="Keys per page."),
        "dim": Const(
            description="Elements per key: 128 BF16 or FP8, or 64 NVFP4 bytes."
        ),
        "scales": Var(description="NVFP4's E4M3 scales per key, one per 16 values."),
        "requests": Var(description="Block-table rows, one sample row each."),
        "blocks": Var(description="64-key blocks per request."),
        "capacity": Var(description="Sample slots per request, in 128-key tiles."),
    },
    inputs={
        "key_cache": Tensor(["pages", "page_size", "dim"]),
        "block_table": Tensor(["requests", "blocks"]),
        "offsets": Tensor(["capacity"]),
        "sample_ends": Tensor(["requests"]),
        "sample_keys": Tensor(["requests", "capacity", "dim"]),
        "samples_per_run": Scalar("int32"),
        "pages_per_run": Scalar("int32"),
        "key_scales": Tensor(["pages", "page_size", "scales"], optional=True),
        "sample_scales": Tensor(["requests", "capacity", "scales"], optional=True),
    },
    outputs={
        "sample_keys": Tensor(
            ["requests", "capacity", "dim"],
            dtype_from="key_cache",
            param="sample_keys",
        ),
        "sample_scales": Tensor(
            ["requests", "capacity", "scales"],
            dtype_from="sample_scales",
            dtype="float8_e4m3fn",
            param="sample_scales",
            optional=True,
        ),
    },
    tags=["arch:sm100", "arch:sm103"],
)


thresholds_from_sample_trace = TraceTemplate(
    op_type="sdsa_thresholds_from_sample",
    description=(
        "Each query row's threshold as the least of its sampled Top scores, with "
        "its threshold-select counters zeroed."
    ),
    axes={
        "rows": Var(description="Query rows."),
        "samples": Var(description="Sampled scores per row."),
        "rank": Var(description="Top positions per row."),
        "counters": Const(description="Candidate and tie counts."),
    },
    inputs={
        "sample_scores": Tensor(["rows", "samples"]),
        "sample_top": Tensor(["rows", "rank"]),
        "thresholds": Tensor(["rows"]),
        "counters": Tensor(["rows", "counters"]),
    },
    outputs={
        "thresholds": Tensor(["rows"], dtype="float32", param="thresholds"),
        "counters": Tensor(["rows", "counters"], dtype="int32", param="counters"),
    },
    tags=["arch:sm100", "arch:sm103"],
)


top_k_from_candidates_trace = TraceTemplate(
    op_type="sdsa_top_k_from_candidates",
    description=(
        "Each query row's exact Top-K keys among the (key, score bits) candidate "
        "and tie pairs that single-head threshold select stored in its range of "
        "slots."
    ),
    axes={
        "rows": Var(description="Query rows."),
        "slots": Var(description="Tie slots, then candidate slots."),
        "pair": Const(description="Key index and score bits."),
        "range": Const(description="A row's first and past-last Top-K slot."),
        "top_k": Var(description="Keys per row."),
    },
    inputs={
        "candidates": Tensor(["rows", "slots", "pair"]),
        "ranges": Tensor(["range", "rows"]),
        "top_keys": Tensor(["rows", "top_k"]),
    },
    outputs={
        "top_keys": Tensor(["rows", "top_k"], dtype="int32", param="top_keys"),
    },
    tags=["arch:sm100", "arch:sm103"],
)

token_sparse_kv_indices_trace = TraceTemplate(
    op_type="sdsa_token_sparse_kv_indices",
    axes={
        "tokens": Var(description="Query tokens."),
        "top_k": Const(description="Key positions per token, a multiple of 512."),
        "requests": Var(description="Block-table rows."),
        "blocks": Var(description="64-key blocks per request."),
        "rows": Var(description="Attention requests, requests_per_token per token."),
        "lists": Const(description="K slots, then V slots.", value=2),
    },
    inputs={
        "positions": Tensor(["tokens", "top_k"]),
        "requests": Tensor(["tokens"]),
        "block_table": Tensor(["requests", "blocks"]),
        "block_tables": Tensor(["rows", "lists", "top_k"]),
        "seq_lens": Tensor(["rows"]),
        "requests_per_token": Scalar("int32"),
    },
    outputs={
        "block_tables": Tensor(
            ["rows", "lists", "top_k"], dtype="int32", param="block_tables"
        ),
        "seq_lens": Tensor(["rows"], dtype="int32", param="seq_lens"),
    },
    description="Token-sparse attention's K/V slot lists from key positions.",
)

group_union_masks_trace = TraceTemplate(
    op_type="sdsa_group_union_masks",
    axes={
        "tokens": Var(
            description="Query tokens, in groups of consecutive tokens, all one size."
        ),
        "top_k": Const(description="Key positions per token, a multiple of 512."),
        "groups": Var(description="Token groups, one union each."),
        "requests": Var(description="Block-table rows."),
        "blocks": Var(description="64-key blocks per request."),
        "unions": Var(description="Union rows."),
        "columns": Var(description="Union capacity in keys."),
        "masks": Var(description="Mask rows."),
        "words": Var(description="Mask words per row, 32 union columns each."),
    },
    inputs={
        "positions": Tensor(["tokens", "top_k"]),
        "query_rows": Tensor(["tokens"]),
        "group_unions": Tensor(["groups"]),
        "requests": Tensor(["groups"]),
        "block_table": Tensor(["requests", "blocks"]),
        "union": Tensor(["unions", "columns"]),
        "union_sizes": Tensor(["unions"]),
        "mask": Tensor(["masks", "words"]),
        "num_keys": Scalar("int32"),
    },
    outputs={
        "union": Tensor(["unions", "columns"], dtype="int32", param="union"),
        "union_sizes": Tensor(["unions"], dtype="int32", param="union_sizes"),
        "mask": Tensor(["masks", "words"], dtype="int32", param="mask"),
    },
    description="Each token group's union of keys as cache slots, and each token's bitmask over it.",
)


_NVFP4_KV_AXES: dict[str, Var | Const] = {
    "pages": Var(description="KV cache pages."),
    "heads": Const(value=1, description="KV heads; the cache is MQA."),
    "page_size": Const(abbrev="ps", description="Tokens per page."),
    "packed_dim": Const(abbrev="pd", description="Packed NVFP4 bytes per token."),
    "scale_dim": Const(abbrev="sd", description="E4M3 block scales per token."),
}
_NVFP4_KV_INPUTS = {
    "k": Tensor(
        ["pages", "heads", "page_size", "packed_dim"],
        param="paged_kv_cache",
        tuple_idx=0,
    ),
    "v": Tensor(
        ["pages", "heads", "page_size", "packed_dim"],
        param="paged_kv_cache",
        tuple_idx=1,
    ),
    "k_sf": Tensor(
        ["pages", "heads", "page_size", "scale_dim"],
        param="kv_cache_sf",
        tuple_idx=0,
    ),
    "v_sf": Tensor(
        ["pages", "heads", "page_size", "scale_dim"],
        param="kv_cache_sf",
        tuple_idx=1,
    ),
}
_NVFP4_KV_OUTPUTS = {
    "out": Tensor(
        ["out_rows", "one", "one", "content_dim"], param="out", dtype_from="out"
    ),
    "block_tables": Tensor(
        ["attention_rows", "sides", "top_k"], param="block_tables", dtype="int32"
    ),
    "seq_lens": Tensor(["attention_rows"], param="seq_lens", dtype="int32"),
}
_NVFP4_KV_CONSTRAINTS = [
    "content_dim == packed_dim * 4",
    "scale_dim * 8 == packed_dim",
]

gather_nvfp4_kv_cache_by_position_trace = TraceTemplate(
    op_type="sdsa_gather_nvfp4_kv_cache_by_position",
    axes={
        **_NVFP4_KV_AXES,
        "rows": Var(description="Query rows, each with top_k key positions."),
        "top_k": Const(abbrev="k", description="Key positions per row."),
        "requests": Var(description="Block-table rows."),
        "blocks": Var(description="Pages per request in the block table."),
        "out_rows": Var(description="FP8 workspace rows: rows * top_k or more."),
        "one": Const(value=1, description="Unit axis of the attention workspace."),
        "content_dim": Const(abbrev="cd", description="FP8 K then V values per token."),
        "attention_rows": Var(
            description="Attention requests: rows * requests_per_row or more."
        ),
        "sides": Const(value=2, description="K and V lists."),
    },
    inputs={
        **_NVFP4_KV_INPUTS,
        "positions": Tensor(["rows", "top_k"]),
        "requests": Tensor(["rows"]),
        "block_table": Tensor(["requests", "blocks"]),
        "out": Tensor(["out_rows", "one", "one", "content_dim"]),
        "block_tables": Tensor(["attention_rows", "sides", "top_k"]),
        "seq_lens": Tensor(["attention_rows"]),
        "lengths": Tensor(["rows"], optional=True),
        "requests_per_row": Scalar("int32"),
        "v_sf_swizzled": Scalar("bool"),
    },
    outputs=dict(_NVFP4_KV_OUTPUTS),
    constraints=list(_NVFP4_KV_CONSTRAINTS),
    description="Selected HND NVFP4 MQA tokens, from key positions, converted to normalized FP8 K/V with their K/V index lists.",
    tags=["arch:sm100", "arch:sm103"],
)

compact_nvfp4_kv_cache_trace = TraceTemplate(
    op_type="sdsa_compact_nvfp4_kv_cache",
    axes={
        **_NVFP4_KV_AXES,
        "rows": Var(description="Query rows, each with top_k key positions."),
        "top_k": Const(abbrev="k", description="Key positions per row."),
        "groups": Var(
            description="Row groups, each converting its selected keys once."
        ),
        "requests": Var(description="Block-table rows."),
        "blocks": Var(description="Pages per request in the block table."),
        "out_rows": Var(
            description="FP8 workspace rows: the groups' regions and the zero row."
        ),
        "one": Const(value=1, description="Unit axis of the attention workspace."),
        "content_dim": Const(abbrev="cd", description="FP8 K then V values per token."),
        "attention_rows": Var(
            description="Attention requests: rows * requests_per_row or more."
        ),
        "sides": Const(value=2, description="K and V lists."),
        "scratch_words": Var(description="int32 scratch elements."),
        "bitmap_words": Var(description="int32 key-bitmap elements."),
    },
    inputs={
        **_NVFP4_KV_INPUTS,
        "positions": Tensor(["rows", "top_k"]),
        "row_groups": Tensor(["rows"]),
        "group_requests": Tensor(["groups"]),
        "block_table": Tensor(["requests", "blocks"]),
        "group_offsets": Tensor(["groups"]),
        "out": Tensor(["out_rows", "one", "one", "content_dim"]),
        "block_tables": Tensor(["attention_rows", "sides", "top_k"]),
        "seq_lens": Tensor(["attention_rows"]),
        "scratch": Tensor(["scratch_words"]),
        "bitmap": Tensor(["bitmap_words"]),
        "group_dense": Tensor(["groups"], optional=True),
        "lengths": Tensor(["rows"], optional=True),
        "max_keys": Scalar("int32"),
        "max_capacity": Scalar("int32"),
        "zero_row": Scalar("int32"),
        "group_base": Scalar("int32"),
        "requests_per_row": Scalar("int32"),
        "v_sf_swizzled": Scalar("bool"),
    },
    outputs=dict(_NVFP4_KV_OUTPUTS),
    constraints=list(_NVFP4_KV_CONSTRAINTS),
    description="Each row group's selected HND NVFP4 MQA tokens converted once to normalized FP8 K/V, and every row's K/V index lists into its group's region.",
    tags=["arch:sm100", "arch:sm103"],
)
