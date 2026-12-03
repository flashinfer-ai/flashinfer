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

Host side of the Cake DeepSeek-V3.2 static sparse MLA decode on Rubin (SM107).

The decode reads the query ``[batch, q_len, 128, 576]`` and the paged latent
cache ``[num_pages, (1,) page_size, 576]`` in one dtype, E4M3 or BF16, and
the int32 sparse indices ``[batch, q_len, top_k]``: rows of the flattened
cache (``page * page_size + offset``).  Token ``q`` of request ``b`` attends
the first ``min(seq_lens[b] - (q_len - 1 - q), top_k)`` entries of its list
(the causal rule among the speculative tokens).  The entries after them are
gathered with a zero weight: each must be -1 (out of range, read as zeros)
or name a row of finite values.  With K a cache row and V its first 512
dims, it writes

    out[b, q, h] = softmax(bmm1_scale * Q K^T) V        (BF16, 512 dims),

zeros for a token that attends no entry.  The softmax runs in FP32; each
probability is rounded to the operand dtype (E4M3 or BF16) before the PV
product, and PV accumulates in FP32.

Work is a 2-CTA cluster per work item: a whole token (its 128 heads), or one
split of a token's KV tiles (128 indices each).  :func:`route` picks the
program and the split plan from host-known values only: the dtype, the
token count ``batch * q_len``, the tile count ``ceil(min(top_k,
max_seq_len) / 128)``, the device's SM count, the cluster capacity of the
in-cluster merge programs and the workspace size.  It never reads a tensor.

1. Split plan.  Tokens within one wave of CTA pairs split as trtllm-gen
   splits them (as many pairs per token as the wave holds, at most 9, then
   as few as give each split the same tile count).  Past one wave, a wave
   runs whole and the rest split over the next.
2. If every token splits and the dtype has an in-cluster merge program of S
   splits (E4M3 S 8 and 2, BF16 S 8) with ``splits - 1 <= S <= splits``,
   whose ``tokens`` clusters of ``2 S`` CTAs fit one wave: that program.  The
   S pairs of a cluster merge their partials in distributed shared memory.
3. Else E4M3 within one wave of pairs: the split program over the plan.
4. Else the persistent program (cluster launch control walks the items) over
   the plan, with a split taken only when it saves the busiest pair at least
   :data:`MIN_SPLIT_SAVING` tiles.

After a plan of 3 or 4 that splits, the split merge reduces the BF16 partial
outputs and base-2 log-sum-exps into ``out`` (one CTA per split token and
head).  The partials live in the caller's ``workspace_buffer`` from its
first 32-byte boundary (the decode stores them 32 bytes at a time):
``tokens * splits * 128`` rows of 1028 bytes and that padding
(:func:`workspace_bytes`); a split plan that does not fit runs every token
whole.  Nothing in the workspace persists between calls, and no state needs
zeroing.

A call allocates no device memory and synchronizes nothing; the tensor maps
are encoded per launch from the caller's tensors, so a CUDA graph replays the
addresses it captured.  The first call of each program loads it (FlashInfer's
JIT, or the prebuilt ``aot/`` library), and the first call that may take an
in-cluster merge queries its occupancy: run both outside graph capture.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Union

import torch

from . import cake_jit

HEADS = 128
LATENT = 512
ROPE = 64
DIM = LATENT + ROPE
TILE = 128  # indices per KV tile
MAX_SPLITS = 9  # the split merge's largest count
# Past one wave, a split that saves the busiest pair fewer tiles than this
# is not worth the merge kernel: every token runs whole.
MIN_SPLIT_SAVING = 9
LOG2E = 1.4426950408889634
DTYPES = {torch.float8_e4m3fn: "e4m3", torch.bfloat16: "bf16"}
# The split counts of the in-cluster merge programs, per dtype.
DSM_SPLITS = {"e4m3": (8, 2), "bf16": (8,)}
# One split piece in the workspace: 128 BF16 partial rows and their FP32 LSEs.
PIECE_ROW_BYTES = LATENT * 2
PIECE_LSE_BYTES = 4
# The LSE pointer of a plan without a split (never written).
NO_SPLIT_BYTES = 16
WORKSPACE_ALIGN = 16
# The decodes store O and the partials 32 bytes at a time, and the merge 16;
# the index ring copies 16 bytes at a time.
OUT_ALIGN = 32
PARTIAL_ALIGN = 32
INDEX_ALIGN = 16


# --------------------------------------------------------------------- the plan


def split_count(tokens: int, tiles: int, sm_count: int) -> int:
    """trtllm-gen's KV split for ``tokens`` tokens of ``tiles`` tiles: as many
    CTA pairs per token as one wave holds, at most :data:`MAX_SPLITS`, then as
    few as give each split the same tile count."""
    want = max(1, min(tiles, MAX_SPLITS, sm_count // (2 * tokens)))
    steps = -(-tiles // want)
    return -(-tiles // steps)


def plan(
    tokens: int, tiles: int, sm_count: int, min_split_saving: int = 0
) -> tuple[int, int]:
    """The ``(whole, splits)`` plan: tokens below ``whole`` run whole, each
    later one in ``splits`` items (one wave of pairs and the rest, see the
    module docstring)."""
    pairs = sm_count // 2
    if tokens <= pairs:
        splits = split_count(tokens, tiles, sm_count)
        return (tokens, 1) if splits == 1 else (0, splits)
    rest = tokens % pairs
    splits = max(1, min(tiles, MAX_SPLITS, pairs // rest)) if rest else 1
    if splits == 1 or tiles - -(-tiles // splits) < min_split_saving:
        return (tokens, 1)
    return (tokens - rest, splits)


@dataclass(frozen=True)
class Route:
    """One call's launch plan: the decode record, the plan ``(whole,
    splits)``, its work items (two CTAs each) and whether the split merge
    follows."""

    decode: str
    whole: int
    splits: int
    items: int
    merge: bool


def workspace_bytes(tokens: int, splits: int) -> int:
    """Workspace bytes of a plan: the split pieces' BF16 partial rows and
    FP32 LSEs (indexed by ``token * splits + split``) from the workspace's
    first :data:`PARTIAL_ALIGN`-byte boundary, which the bytes before it
    count, or the never-written LSE word of a plan without a split."""
    if splits <= 1:
        return NO_SPLIT_BYTES
    pad = PARTIAL_ALIGN - WORKSPACE_ALIGN
    return pad + tokens * splits * HEADS * (PIECE_ROW_BYTES + PIECE_LSE_BYTES)


def _record(variant: str, arch: str, **build: Any) -> str:
    name = cake_jit.record_for(variant, arch, **build)
    if name is None:
        raise RuntimeError(
            f"Cake DSv3.2 sparse MLA decode ships no {variant} program for "
            f"{arch} with {build}"
        )
    return name


@functools.lru_cache(maxsize=4096)
def route(
    dtype: str, tokens: int, tiles: int, device_index: int, workspace: int
) -> Route:
    """The launch plan of a call (host-known values only; see the module
    docstring).  ``workspace`` is the caller's workspace size in bytes."""
    arch = cake_jit.device_arch(device_index)
    sm = cake_jit.sm_count(device_index)
    whole, splits = plan(tokens, tiles, sm)
    if whole == 0 and splits > 1:
        for dsm in DSM_SPLITS[dtype]:
            if not splits - 1 <= dsm <= splits:
                continue
            name = _record("split", arch, dtype=dtype, dsm_splits=dsm)
            if cake_jit.max_active_clusters(name, device_index) >= tokens:
                return Route(name, 0, dsm, tokens * dsm, False)
    if dtype == "e4m3" and tokens <= sm // 2:
        name = _record("split", arch, dtype=dtype, dsm_splits=1)
    else:
        name = _record("persistent", arch, dtype=dtype)
        whole, splits = plan(tokens, tiles, sm, MIN_SPLIT_SAVING)
    if splits > 1 and workspace_bytes(tokens, splits) > workspace:
        whole, splits = tokens, 1
    return Route(name, whole, splits, whole + (tokens - whole) * splits, splits > 1)


# --------------------------------------------------------------------- the call


def _check_tensor(
    name: str,
    t: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
    if t.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {t.dtype}")
    if t.device != device:
        raise ValueError(f"{name} is on {t.device}, the query on {device}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _problem(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    top_k: int,
    max_seq_len: int,
) -> tuple[str, int, int]:
    """Validate a call; returns ``(dtype, batch, q_len)``."""
    if query.ndim != 4 or query.shape[-1] != DIM:
        raise ValueError(
            "the Cake DSv3.2 sparse MLA decode takes a query "
            f"[batch, q_len, {HEADS}, {DIM}], got {tuple(query.shape)}"
        )
    batch, q_len, heads = (int(v) for v in query.shape[:3])
    if heads != HEADS:
        raise ValueError(
            f"the Cake DSv3.2 sparse MLA decode serves {HEADS} query heads, got {heads}"
        )
    dtype = DTYPES.get(query.dtype)
    if dtype is None:
        raise ValueError(
            "the Cake DSv3.2 sparse MLA decode takes a float8_e4m3fn or bfloat16 "
            f"query, got {query.dtype}"
        )
    device = query.device
    if not query.is_contiguous():
        raise ValueError("query must be contiguous")
    if kv_cache.dtype != query.dtype:
        raise ValueError(
            f"kv_cache must have the query's dtype {query.dtype}, got {kv_cache.dtype}"
        )
    if kv_cache.ndim not in (3, 4) or (kv_cache.ndim == 4 and kv_cache.shape[1] != 1):
        raise ValueError(
            "kv_cache must be [num_pages, page_size, 576] or "
            f"[num_pages, 1, page_size, 576], got {tuple(kv_cache.shape)}"
        )
    if kv_cache.shape[-1] != DIM:
        raise ValueError(
            f"kv_cache rows must have {DIM} dims, got {kv_cache.shape[-1]}"
        )
    if kv_cache.device != device:
        raise ValueError(f"kv_cache is on {kv_cache.device}, the query on {device}")
    if not kv_cache.is_contiguous():
        raise ValueError(
            "kv_cache must be contiguous: the indices are rows of the flattened cache"
        )
    if top_k < 1 or top_k % 4:
        raise ValueError(
            f"sparse_mla_top_k must be a positive multiple of 4, got {top_k}"
        )
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    _check_tensor(
        "block_tables", block_tables, (batch, q_len, top_k), torch.int32, device
    )
    if block_tables.data_ptr() % INDEX_ALIGN:
        raise ValueError(
            f"block_tables must be {INDEX_ALIGN}-byte aligned: the decode copies "
            f"its indices {INDEX_ALIGN} bytes at a time"
        )
    _check_tensor("seq_lens", seq_lens, (batch,), torch.int32, device)
    _check_tensor("out", out, (batch, q_len, HEADS, LATENT), torch.bfloat16, device)
    if out.data_ptr() % OUT_ALIGN:
        raise ValueError(
            f"out must be {OUT_ALIGN}-byte aligned: the decode stores it "
            f"{OUT_ALIGN} bytes at a time"
        )
    if workspace_buffer.device != device or not workspace_buffer.is_contiguous():
        raise ValueError(
            "workspace_buffer must be a contiguous buffer on the query's device"
        )
    if workspace_buffer.element_size() != 1:
        raise ValueError(
            f"workspace_buffer must be int8 or uint8, got {workspace_buffer.dtype}"
        )
    if workspace_buffer.data_ptr() % WORKSPACE_ALIGN:
        raise ValueError(f"workspace_buffer must be {WORKSPACE_ALIGN}-byte aligned")
    return dtype, batch, q_len


def rubin_dsv32_sparse_mla_decode(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    max_seq_len: int,
    sparse_mla_top_k: int,
    bmm1_scale: Union[float, int],
    enable_pdl: bool,
) -> torch.Tensor:
    """Run the decode into the caller's ``out`` on the current stream and
    return it.  ``bmm1_scale`` is the softmax scale of the logits (a host
    number); ``enable_pdl`` sets the decode's programmatic-dependent launch
    (the split merge always waits for it that way)."""
    top_k = int(sparse_mla_top_k)
    dtype, batch, q_len = _problem(
        query,
        kv_cache,
        block_tables,
        seq_lens,
        out,
        workspace_buffer,
        top_k,
        int(max_seq_len),
    )
    tokens = batch * q_len
    if tokens == 0:
        return out
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    tiles = max(1, -(-min(top_k, int(max_seq_len)) // TILE))
    r = route(dtype, tokens, tiles, device_index, int(workspace_buffer.numel()))
    # Bytes from here on, whatever the workspace's shape.
    ws = workspace_buffer.view(-1).view(torch.uint8)
    if r.merge:
        pieces = tokens * r.splits * HEADS
        pad = -ws.data_ptr() % PARTIAL_ALIGN
        lse_at = pad + pieces * PIECE_ROW_BYTES
        part_o = ws[pad:lse_at].view(torch.bfloat16)
        part_lse = ws[lse_at : lse_at + pieces * PIECE_LSE_BYTES].view(torch.float32)
        pieces_rows = part_o.view(-1, LATENT)
    else:
        part_o = out
        part_lse = ws[:NO_SPLIT_BYTES].view(torch.float32)
        pieces_rows = out
    if dtype == "e4m3":
        q, kv = query.view(torch.uint8), kv_cache.view(torch.uint8)
    else:
        q, kv = query, kv_cache
    values = {
        "tmap_q": q,
        "tmap_kv": kv,
        "tmap_o": out,
        "tmap_po": pieces_rows,
        "O": out,
        "partial_O": part_o,
        "partial_lse": part_lse,
        "indices": block_tables,
        "seq_lens_kv": seq_lens,
        "scale_log2": float(bmm1_scale) * LOG2E,
        "topk": top_k,
        "index_stride": top_k,
        "seq_q": q_len,
        "num_splits": r.splits,
        "num_whole": r.whole,
    }
    record = cake_jit.MODULES[r.decode]
    grid = cake_jit.launch_grid(record, items=r.items)
    cake_jit.run_module(
        r.decode,
        cake_jit.launch_args(record, values, grid, enable_pdl=bool(enable_pdl)),
        device_index=device_index,
    )
    if r.merge:
        # The split tokens only: pieces from token ``whole`` on, into their rows of out.
        rows = r.whole * r.splits * HEADS
        merge = _record("merge", cake_jit.device_arch(device_index))
        merge_record = cake_jit.MODULES[merge]
        merge_values = {
            "partial_O": part_o[rows * LATENT :],
            "partial_lse": part_lse[rows:],
            "O": out.view(tokens, HEADS, LATENT)[r.whole :],
            "num_heads": HEADS,
            "num_splits": r.splits,
        }
        grid = cake_jit.launch_grid(merge_record, tokens=tokens - r.whole, heads=HEADS)
        cake_jit.run_module(
            merge,
            cake_jit.launch_args(merge_record, merge_values, grid, enable_pdl=True),
            device_index=device_index,
        )
    return out


def unsupported_reason(
    *,
    num_heads: int,
    dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    sparse_mla_top_k: int,
) -> str | None:
    """Why the decode does not serve a call of these host-known facts, or
    ``None`` when it does (the device is checked at launch)."""
    if num_heads != HEADS:
        return f"{HEADS} query heads only, got {num_heads}"
    if dtype not in DTYPES:
        return f"float8_e4m3fn or bfloat16 query and cache only, got {dtype}"
    if kv_lora_rank != LATENT or qk_rope_head_dim != ROPE:
        return (
            f"kv_lora_rank {LATENT} and qk_rope_head_dim {ROPE} only, got "
            f"{kv_lora_rank} and {qk_rope_head_dim}"
        )
    if sparse_mla_top_k < 1 or sparse_mla_top_k % 4:
        return f"a positive sparse_mla_top_k that is a multiple of 4, got {sparse_mla_top_k}"
    return None


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Whether ``device`` (default: the current CUDA device) is a CUDA device
    of an exported target (compute capability 10.7)."""
    if not torch.cuda.is_available():
        return False
    resolved = torch.device(device if device is not None else "cuda")
    if resolved.type != "cuda":
        return False
    index = resolved.index
    if index is None:
        index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(index)
    return cake_jit.arch_for_capability(capability) is not None


__all__ = [
    "DSM_SPLITS",
    "HEADS",
    "MIN_SPLIT_SAVING",
    "Route",
    "is_supported",
    "plan",
    "route",
    "rubin_dsv32_sparse_mla_decode",
    "split_count",
    "unsupported_reason",
    "workspace_bytes",
]
