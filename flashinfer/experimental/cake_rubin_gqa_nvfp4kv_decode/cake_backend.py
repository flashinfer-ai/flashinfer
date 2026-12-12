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

Host side of the Cake paged GQA decode on Rubin (SM107) of an E4M3 query over
an NVFP4 K / V cache.

The decode reads, in place:

- the E4M3 query ``[batch, num_qo_heads, 128]`` (one token per request);
- the K and V codes ``[num_pages, num_kv_heads, page_size, 64]`` (``uint8``,
  two E2M1 values a byte, the even one in the low nibble) and their E4M3
  block scales ``[num_pages, num_kv_heads, page_size, 8]``, one per 16 values,
  V's in the 4-token interleave of
  :func:`flashinfer.nvfp4_quantize_paged_kv_cache` (the ``HND`` layout and
  scale order FlashInfer's NVFP4 KV cache uses);
- the int32 page table ``[batch, max_pages]`` and KV lengths ``[batch]``.

It writes ``O = softmax(bmm1_scale * Q K^T) V * bmm2_scale``, E4M3 or BF16,
``[batch, num_qo_heads, 128]``.  ``bmm1_scale`` holds the softmax scale with
the query's and K's tensor scales folded in, ``bmm2_scale`` V's over the
output's, both host floats (the kernel takes them as scalars).

Every view the kernel reads is a view of the caller's tensors: the query as
``[batch * num_qo_heads, 128]`` rows of any row stride, each cache pool and
scale pool as rows of 64 / 128 bytes.  A tensor that has no such view (a
K / V pool interleaved in one tensor, a non-dense pool) is refused, never
copied.

Work is one (request, KV head, split) item; a request's 128-key blocks split
over ``num_splits`` items when the batch leaves SMs idle (:func:`plan`, the
plan of the kernel's own tests): the last split to finish merges the others'
partials in split order and resets its counter.  The plan reads host values
only: the batch, the heads, ``max_seq_len`` and the SM count.

Buffers: the splits' partials live in the caller's ``workspace``
(:func:`workspace_bytes`), the split counters in the caller's ``counters``
(:func:`counter_bytes`, int32, zero when allocated; the kernel leaves them
zero).  With one split neither is read.  A launch allocates nothing,
synchronizes nothing and can be captured in a CUDA graph.  Never run two
calls concurrently on one workspace or counter buffer.
"""

from __future__ import annotations

from typing import Any

import torch

from . import cake_jit

HEAD_DIM = 128
# Keys a block of the kernel; a request's blocks split over work items.
BLOCK_N = 128
# Blocks a split at least: a split's CTA pays about a microsecond before its
# first scores.
MIN_BLOCKS = 2
# The kernel's (max, sum) staging of a merge: num_splits * n_q * 2 words at most.
ML_WORDS = 1536
# Query heads a KV head at most (the larger query tile).
MAX_GROUP = 16
PAGE_SIZES = (16, 32, 64)
# FP32 words of one split item's partial output and of its (max, sum) pairs.
_PART_O_WORDS = MAX_GROUP * HEAD_DIM
_PART_ML_WORDS = MAX_GROUP * 2
_OUT_KIND = {torch.float8_e4m3fn: "e4m3", torch.bfloat16: "bf16"}


def is_rubin(capability: tuple[int, int]) -> bool:
    """Whether a device of compute capability ``capability`` is an exported
    target of the package."""
    return cake_jit.arch_for_capability(capability) is not None


def query_tile(group: int) -> int | None:
    """The query tile (``n_q``) of the program serving ``group`` query heads
    per KV head, or ``None`` past the larger tile."""
    if 1 <= group <= 8:
        return 8
    if group <= MAX_GROUP:
        return 16
    return None


def plan(
    batch: int, num_kv_heads: int, max_seq_len: int, sm_count: int, n_q: int
) -> tuple[int, int]:
    """``(num_splits, blocks_per_split)``: as many splits of each request's
    128-key blocks as one wave of the SMs holds (a CTA an SM), every split at
    least :data:`MIN_BLOCKS` blocks, within the merge's staging."""
    blocks = max(1, -(-int(max_seq_len) // BLOCK_N))
    items = int(batch) * int(num_kv_heads)
    splits = max(
        1,
        min(-(-blocks // MIN_BLOCKS), int(sm_count) // items, ML_WORDS // (2 * n_q)),
    )
    per_split = -(-blocks // splits)
    return -(-blocks // per_split), per_split


def workspace_bytes(batch: int, num_kv_heads: int, num_splits: int) -> int:
    """Workspace bytes of a launch: the splits' partial outputs, then their
    ``(max, sum)`` pairs (none with one split)."""
    if num_splits <= 1:
        return 0
    parts = int(batch) * int(num_kv_heads) * int(num_splits)
    return parts * (_PART_O_WORDS + _PART_ML_WORDS) * 4


def counter_bytes(batch: int, num_kv_heads: int) -> int:
    """Counter-buffer bytes of a launch: one int32 split counter a (request,
    KV head)."""
    return int(batch) * int(num_kv_heads) * 4


def _rows(tensor: torch.Tensor, width: int, name: str) -> torch.Tensor:
    """``tensor`` as ``[-1, width]`` bytes rows, a view (never a copy)."""
    try:
        return tensor.view(torch.uint8).view(-1, width)
    except RuntimeError as exc:
        raise ValueError(
            f"{name} {tuple(tensor.shape)} with strides {tuple(tensor.stride())} "
            f"has no view as rows of {width} bytes; the Rubin NVFP4-KV decode reads "
            "it in place (a dense pool, K and V in separate tensors)"
        ) from exc


def _buffer(
    flat: torch.Tensor, offset: int, nbytes: int, dtype: torch.dtype
) -> torch.Tensor:
    return flat[offset : offset + nbytes].view(dtype)


def _bytes_of(buffer: torch.Tensor, name: str) -> torch.Tensor:
    if not buffer.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return buffer.view(-1).view(torch.uint8)


def paged_decode(
    query: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    *,
    bmm1_scale: float,
    bmm2_scale: float,
    out: torch.Tensor,
    workspace: torch.Tensor,
    counters: torch.Tensor | None,
) -> torch.Tensor:
    """Launch the decode on the current torch stream of the query's device
    and return ``out`` (see the module docstring for the tensors).
    ``counters`` may be ``None`` only when the plan takes one split."""
    if query.device.type != "cuda":
        raise ValueError("the Rubin NVFP4-KV decode runs on a CUDA device")
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    arch = cake_jit.device_arch(device_index)
    if query.dtype != torch.float8_e4m3fn or query.dim() != 3:
        raise ValueError(
            "the query must be float8_e4m3fn [batch, num_qo_heads, 128], got "
            f"{query.dtype} {tuple(query.shape)}"
        )
    batch, num_qo_heads, head_dim = query.shape
    if head_dim != HEAD_DIM:
        raise ValueError(
            f"the Rubin NVFP4-KV decode serves head_dim 128, got {head_dim}"
        )
    for name, pool, width in (
        ("k_codes", k_codes, 64),
        ("v_codes", v_codes, 64),
        ("k_scales", k_scales, 8),
        ("v_scales", v_scales, 8),
    ):
        if pool.dim() != 4 or pool.shape[-1] != width or pool.element_size() != 1:
            raise ValueError(
                f"{name} must be [num_pages, num_kv_heads, page_size, {width}] bytes, "
                f"got {pool.dtype} {tuple(pool.shape)}"
            )
    num_pages, num_kv_heads, page_size, _ = k_codes.shape
    for name, pool in (
        ("v_codes", v_codes),
        ("k_scales", k_scales),
        ("v_scales", v_scales),
    ):
        if tuple(pool.shape[:3]) != (num_pages, num_kv_heads, page_size):
            raise ValueError(
                f"{name} {tuple(pool.shape)} does not match k_codes {tuple(k_codes.shape)}"
            )
    if page_size not in PAGE_SIZES:
        raise ValueError(
            f"the Rubin NVFP4-KV decode serves page sizes {PAGE_SIZES}, got {page_size}"
        )
    if num_qo_heads % num_kv_heads:
        raise ValueError(
            f"num_qo_heads {num_qo_heads} is not a multiple of num_kv_heads {num_kv_heads}"
        )
    group = num_qo_heads // num_kv_heads
    n_q = query_tile(group)
    if n_q is None:
        raise ValueError(
            f"the Rubin NVFP4-KV decode serves at most {MAX_GROUP} query heads per "
            f"KV head, got {group}"
        )
    out_kind = _OUT_KIND.get(out.dtype)
    if out_kind is None or tuple(out.shape) != tuple(query.shape):
        raise ValueError(
            "out must be float8_e4m3fn or bfloat16 of the query's shape, got "
            f"{out.dtype} {tuple(out.shape)}"
        )
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    if (
        block_tables.dtype != torch.int32
        or block_tables.dim() != 2
        or block_tables.shape[0] != batch
        or not block_tables.is_contiguous()
    ):
        raise ValueError(
            "block_tables must be a contiguous int32 [batch, max_pages] table, got "
            f"{block_tables.dtype} {tuple(block_tables.shape)}"
        )
    if seq_lens.dtype == torch.uint32:
        seq_lens = seq_lens.view(torch.int32)
    if (
        seq_lens.dtype != torch.int32
        or tuple(seq_lens.shape) != (batch,)
        or not seq_lens.is_contiguous()
    ):
        raise ValueError(
            "seq_lens must be a contiguous int32 [batch] tensor, got "
            f"{seq_lens.dtype} {tuple(seq_lens.shape)}"
        )
    name = cake_jit.record_for(
        "swapab", arch, page_size=page_size, n_q=n_q, out=out_kind
    )
    if name is None:
        raise RuntimeError(
            f"no Rubin NVFP4-KV decode program for page_size {page_size}, query tile "
            f"{n_q}, {out_kind} output on {arch}"
        )
    sm_count = cake_jit.sm_count(device_index)
    num_splits, blocks_per_split = plan(batch, num_kv_heads, max_seq_len, sm_count, n_q)
    num_work = batch * num_kv_heads * num_splits
    flat = _bytes_of(workspace, "workspace")
    need = workspace_bytes(batch, num_kv_heads, num_splits)
    if flat.numel() < need:
        raise ValueError(
            f"the workspace holds {flat.numel()} bytes; this launch needs {need}"
        )
    parts = batch * num_kv_heads * num_splits
    o_bytes = parts * _PART_O_WORDS * 4 if num_splits > 1 else 0
    ml_bytes = parts * _PART_ML_WORDS * 4 if num_splits > 1 else 0
    if num_splits > 1:
        if counters is None:
            raise ValueError("a split launch needs a zero-initialized counter buffer")
        counter_flat = _bytes_of(counters, "counters")
        need = counter_bytes(batch, num_kv_heads)
        if counter_flat.numel() < need:
            raise ValueError(
                f"the counter buffer holds {counter_flat.numel()} bytes; this launch "
                f"needs {need}"
            )
        split_count = _buffer(counter_flat, 0, need, torch.int32)
    else:
        split_count = _buffer(flat, 0, 0, torch.int32)
    values: dict[str, Any] = {
        "q": _rows(query, HEAD_DIM, "query"),
        "k_codes": _rows(k_codes, 64, "k_codes"),
        "v_codes": _rows(v_codes, 64, "v_codes"),
        "k_scales": _rows(k_scales, 128, "k_scales"),
        "v_scales": _rows(v_scales, 128, "v_scales"),
        # The kernel takes both output pointers and writes the one of its
        # build's dtype: both name out's bytes.
        "out_e4m3": out.view(torch.uint8),
        "out_bf16": out.view(torch.bfloat16),
        "page_table": block_tables,
        "max_pages": int(block_tables.shape[1]),
        "seq_lens": seq_lens,
        "bmm1_scale": float(bmm1_scale),
        "bmm2_scale": float(bmm2_scale),
        "num_heads_q": num_qo_heads,
        "num_heads_kv": num_kv_heads,
        "group": group,
        "num_splits": num_splits,
        "blocks_per_split": blocks_per_split,
        "num_work": num_work,
        "part_o": _buffer(flat, 0, o_bytes, torch.float32),
        "part_ml": _buffer(flat, o_bytes, ml_bytes, torch.float32),
        "split_count": split_count,
    }
    record = cake_jit.MODULES[name]
    grid = cake_jit.launch_grid(record, work_items=num_work, sm_count=sm_count)
    cake_jit.run_module(name, values, grid=grid, device_index=device_index)
    return out


def unsupported_reason(
    *,
    q_len_per_req: int | None,
    cum_seq_lens_q: torch.Tensor | None,
    max_seq_len: int,
    window_left: int,
    sinks: Any,
    mask: torch.Tensor | None,
    skip_softmax_threshold_scale_factor: float | None,
    enable_block_sparse_attention: bool,
    uses_shared_paged_kv_idx: bool,
    bmm1_scale: Any,
    bmm2_scale: Any,
    bmm1_scale_log2: torch.Tensor | None,
    out_dtype: Any,
    return_lse: bool,
    lse: torch.Tensor | None,
) -> str | None:
    """Why :func:`trtllm_decode` refuses a call of
    :func:`flashinfer.decode.trtllm_batch_decode_with_kv_cache`, or ``None``."""
    if q_len_per_req != 1 or cum_seq_lens_q is not None:
        return "it decodes one query token per request (q_len_per_req=1)"
    if window_left != -1 and window_left < int(max_seq_len) - 1:
        return "it has no sliding window (window_left must not bind)"
    if sinks is not None:
        return "it has no attention sinks"
    if mask is not None:
        return "it takes no mask"
    if skip_softmax_threshold_scale_factor not in (None, 1e-30):
        return "it has no skip-softmax"
    if enable_block_sparse_attention:
        return "it has no block-sparse attention"
    if not uses_shared_paged_kv_idx:
        return "it reads K and V through one page table (uses_shared_paged_kv_idx=True)"
    if bmm1_scale_log2 is not None or not all(
        isinstance(scale, (int, float)) for scale in (bmm1_scale, bmm2_scale)
    ):
        return "it takes host float bmm1_scale and bmm2_scale (not device tensors)"
    if out_dtype not in _OUT_KIND:
        return "it writes float8_e4m3fn or bfloat16 output"
    if return_lse or lse is not None:
        return "it writes no LSE"
    return None


def trtllm_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_block_scales: torch.Tensor,
    v_block_scales: torch.Tensor,
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    *,
    bmm1_scale: Any,
    bmm2_scale: Any,
    out: torch.Tensor,
    multi_ctas_kv_counter_buffer: torch.Tensor | None,
    **call: Any,
) -> torch.Tensor:
    """The ``backend="cake"`` route of
    :func:`flashinfer.decode.trtllm_batch_decode_with_kv_cache` on SM107 for an
    E4M3 query over an NVFP4 ``HND`` cache.  ``call`` holds the call's other
    arguments :func:`unsupported_reason` reads; a call it refuses raises
    ``ValueError``.  ``enable_pdl`` is ignored: the decode launches without
    programmatic dependent launch.  Without ``multi_ctas_kv_counter_buffer`` a
    split launch takes a fresh zeroed counter buffer, as the ``trtllm-gen``
    backend does; pass one (zero when allocated) to keep the call free of
    allocation."""
    reason = unsupported_reason(
        max_seq_len=max_seq_len,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        out_dtype=out.dtype,
        **call,
    )
    if reason is not None:
        raise ValueError(f"backend='cake' NVFP4-KV decode on SM107: {reason}")
    batch, num_qo_heads, _ = query.shape
    num_kv_heads = k_cache.shape[-3]
    counters = multi_ctas_kv_counter_buffer
    if counters is None and num_qo_heads % num_kv_heads == 0:
        n_q = query_tile(num_qo_heads // num_kv_heads)
        if n_q is not None:
            device_index = query.device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
            splits, _ = plan(
                batch, num_kv_heads, max_seq_len, cake_jit.sm_count(device_index), n_q
            )
            if splits > 1:
                counters = torch.zeros(
                    counter_bytes(batch, num_kv_heads),
                    dtype=torch.uint8,
                    device=query.device,
                )
    return paged_decode(
        query,
        k_cache,
        v_cache,
        k_block_scales,
        v_block_scales,
        block_tables,
        seq_lens,
        max_seq_len,
        bmm1_scale=float(bmm1_scale),
        bmm2_scale=float(bmm2_scale),
        out=out,
        workspace=workspace_buffer,
        counters=counters,
    )


__all__ = [
    "BLOCK_N",
    "HEAD_DIM",
    "MAX_GROUP",
    "PAGE_SIZES",
    "counter_bytes",
    "is_rubin",
    "paged_decode",
    "plan",
    "query_tile",
    "trtllm_decode",
    "unsupported_reason",
    "workspace_bytes",
]
