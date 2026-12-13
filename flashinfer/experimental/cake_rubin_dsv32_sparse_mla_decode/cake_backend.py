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
not attended and may hold any value: the decode masks their scores and
gathers their V rows as zeros.  With K a cache row and V its first 512 dims
and ``bmm1_scale`` in the range :func:`_problem` checks, it writes

    out[b, q, h] = softmax(bmm1_scale * Q K^T) V        (BF16, 512 dims),

zeros for a token that attends no entry, and zeros for every token of a
cache without rows or of a zero ``max_seq_len``.  The softmax runs in FP32; each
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
head).  Each split's log-sum-exp is absolute in FP32: its largest scaled
logit plus the log of its sum.  So a split plan needs every scaled logit
finite in FP32; and where the largest exceeds 2^20 in magnitude, splits
whose largest logits tie within the FP32 spacing there lose part of their
relative weight.  A whole token subtracts its largest logit before scaling
and has neither limit.  The partials live in the caller's ``workspace_buffer`` from its
first 32-byte boundary (the decode stores them 32 bytes at a time):
``tokens * splits * 128`` rows of 1028 bytes and that padding
(:func:`workspace_bytes`); a split plan that does not fit runs every token
whole.  Nothing in the workspace persists between calls, and no state needs
zeroing.  ``out`` may not overlap the workspace.

A call allocates no device memory and synchronizes nothing; the tensor maps
are encoded per launch from the caller's tensors, so a CUDA graph replays the
addresses it captured.  The programs are the generated
``flashinfer.jit.cake_rubin_dsv32_sparse_mla_decode`` constants.  The first
call of each program builds and loads it through FlashInfer's JIT, and the
first call that may take an in-cluster merge queries its occupancy (the
binding's ``max_active_clusters``): run both outside graph capture.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Union

import torch
import tvm_ffi

from ...jit import cake_rubin_dsv32_sparse_mla_decode as programs
from ...jit.cake_program import CakeProgram
from ...jit.cpp_ext import get_cuda_version, is_cuda_version_at_least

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
# The kernels round top_k up to whole tiles in int32, ``(top_k + 127) / 128``:
# a larger top_k overflows it.
MAX_TOP_K = 2**31 - TILE
# The softmax runs in base 2 on the FP32 ``bmm1_scale * log2(e)``.  It must be
# a normal number (the fast-math build flushes a subnormal one to zero) whose
# 4 / x, the softmax's rescale threshold, is finite: this range holds both.
MIN_SCALE_LOG2 = 2.0**-125
MAX_SCALE_LOG2 = 2.0**125
DTYPES = {torch.float8_e4m3fn: "e4m3", torch.bfloat16: "bf16"}
# The BF16 programs take more shared memory than the opt-in allows: they run in
# the oversized mode, which the CUDA 13.4 toolkit introduced.
MIN_CUDA = {"bf16": "13.4"}
# The split counts of the in-cluster merge programs, per dtype.
DSM_SPLITS = {"e4m3": (8, 2), "bf16": (8,)}
# The split decode of (dtype, in-cluster merge splits): 1 takes whole or split
# tokens, a split plan's partials going to the merge.
SPLIT = {
    ("e4m3", 1): programs.SPLIT_E4M3,
    ("e4m3", 8): programs.SPLIT_E4M3_DSM8,
    ("e4m3", 2): programs.SPLIT_E4M3_DSM2,
    ("bf16", 8): programs.SPLIT_BF16_DSM8,
}
PERSISTENT = {"e4m3": programs.PERSISTENT_E4M3, "bf16": programs.PERSISTENT_BF16}
MERGE = programs.MERGE
# Two CTAs per work item of a decode.
ITEM_CTAS = 2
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
# The query and cache tensor maps need a 16-byte aligned base address.
MAP_ALIGN = 16
# The workspace is bytes: the decode reinterprets it as partials and LSEs.
WORKSPACE_DTYPES = (torch.int8, torch.uint8)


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
    """One call's launch plan: the decode program, the plan ``(whole,
    splits)``, its work items (two CTAs each) and whether the split merge
    follows."""

    decode: CakeProgram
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


@functools.cache
def device_target(device_index: int) -> str:
    """The exact target the programs ship for the device (``sm_107a``); a
    device of another compute capability is refused."""
    capability = tuple(torch.cuda.get_device_capability(device_index))
    target = MERGE.target_for(capability)
    if target is None:
        raise RuntimeError(
            f"device {device_index} (capability {capability}) is not a target of "
            f"the Cake DSv3.2 sparse MLA decode; its targets are {MERGE.targets}"
        )
    return target


@functools.cache
def toolkit_reason(dtype: str) -> str | None:
    """Why the CUDA toolkit FlashInfer's JIT builds with cannot build the
    programs of ``dtype``, or ``None`` when it can (fixed per process)."""
    required = MIN_CUDA.get(dtype)
    if required is None or is_cuda_version_at_least(required):
        return None
    return (
        f"the {dtype} programs need CUDA {required} or newer (oversized shared "
        f"memory); the CUDA toolkit found is {get_cuda_version()}"
    )


@functools.cache
def sm_count(device_index: int) -> int:
    """The device's SM count (fixed per process)."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.cache
def max_active_clusters(program: CakeProgram, device_index: int) -> int:
    """Clusters of a decode program's launch the device holds at once: the
    binding's occupancy query at the program's launch record (fixed per
    process and device)."""
    module = program.load(device_target(device_index))
    return int(
        module.max_active_clusters(
            int(device_index),
            *program.block,
            *program.cluster,
            program.dynamic_smem_bytes,
            program.cooperative,
        )
    )


@functools.lru_cache(maxsize=4096)
def route(
    dtype: str, tokens: int, tiles: int, device_index: int, workspace: int
) -> Route:
    """The launch plan of a call (host-known values only; see the module
    docstring).  ``workspace`` is the caller's workspace size in bytes."""
    sm = sm_count(device_index)
    whole, splits = plan(tokens, tiles, sm)
    if whole == 0 and splits > 1:
        for dsm in DSM_SPLITS[dtype]:
            if not splits - 1 <= dsm <= splits:
                continue
            program = SPLIT[dtype, dsm]
            if max_active_clusters(program, device_index) >= tokens:
                return Route(program, 0, dsm, tokens * dsm, False)
    if dtype == "e4m3" and tokens <= sm // 2:
        program = SPLIT[dtype, 1]
    else:
        program = PERSISTENT[dtype]
        whole, splits = plan(tokens, tiles, sm, MIN_SPLIT_SAVING)
    if splits > 1 and workspace_bytes(tokens, splits) > workspace:
        whole, splits = tokens, 1
    return Route(program, whole, splits, whole + (tokens - whole) * splits, splits > 1)


def _launch(
    program: CakeProgram,
    values: dict[str, Any],
    grid: tuple[int, int, int],
    *,
    enable_pdl: bool,
    device_index: int,
) -> None:
    """Launch ``program`` with its binding's arguments by name (``values``,
    the PDL switch and the grid) on the current stream of the device."""
    named = {**values, "enable_pdl": int(enable_pdl)}
    named.update(zip(("grid_x", "grid_y", "grid_z"), grid, strict=True))
    entry = program.entry(device_target(device_index))
    stream = torch.cuda.current_stream(device_index).cuda_stream
    with tvm_ffi.use_raw_stream(tvm_ffi.device(f"cuda:{device_index}"), stream):
        entry(*(named[name] for name in program.args))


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
    bmm1_scale: float,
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
    if query.numel() and query.data_ptr() % MAP_ALIGN:
        raise ValueError(
            f"query must be {MAP_ALIGN}-byte aligned: the decode reads it through "
            "a tensor map"
        )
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
    if kv_cache.numel() and kv_cache.data_ptr() % MAP_ALIGN:
        raise ValueError(
            f"kv_cache must be {MAP_ALIGN}-byte aligned: the decode reads it "
            "through a tensor map"
        )
    if top_k < 1 or top_k % 4 or top_k > MAX_TOP_K:
        raise ValueError(
            f"sparse_mla_top_k must be a positive multiple of 4 of at most "
            f"{MAX_TOP_K}, got {top_k}"
        )
    if max_seq_len < 0:
        raise ValueError(f"max_seq_len must be non-negative, got {max_seq_len}")
    if not MIN_SCALE_LOG2 <= bmm1_scale * LOG2E <= MAX_SCALE_LOG2:
        raise ValueError(
            "bmm1_scale must be positive, with bmm1_scale * log2(e) in "
            f"[2^-125, 2^125], got {bmm1_scale}: the softmax subtracts each "
            "row's largest score, the largest scaled one only for a positive "
            "scale, and runs in base 2 on that FP32 product"
        )
    reason = toolkit_reason(dtype)
    if reason is not None:
        raise ValueError(reason)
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
    if workspace_buffer.dtype not in WORKSPACE_DTYPES:
        raise ValueError(
            f"workspace_buffer must be int8 or uint8, got {workspace_buffer.dtype}"
        )
    if workspace_buffer.data_ptr() % WORKSPACE_ALIGN:
        raise ValueError(f"workspace_buffer must be {WORKSPACE_ALIGN}-byte aligned")
    out_at, ws_at = out.data_ptr(), workspace_buffer.data_ptr()
    if out.numel() and workspace_buffer.numel():
        out_end = out_at + out.numel() * out.element_size()
        if out_at < ws_at + workspace_buffer.numel() and ws_at < out_end:
            raise ValueError(
                "out overlaps workspace_buffer: the decode writes split partials "
                "into the workspace while it writes out"
            )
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
    return it.  ``bmm1_scale`` is the softmax scale of the logits (a positive
    host number); ``enable_pdl`` sets the decode's programmatic-dependent
    launch (the split merge always waits for it that way).  ``out`` may not
    overlap ``workspace_buffer``."""
    top_k = int(sparse_mla_top_k)
    scale = float(bmm1_scale)
    dtype, batch, q_len = _problem(
        query,
        kv_cache,
        block_tables,
        seq_lens,
        out,
        workspace_buffer,
        top_k,
        int(max_seq_len),
        scale,
    )
    tokens = batch * q_len
    if tokens == 0:
        return out
    if kv_cache.numel() == 0 or int(max_seq_len) == 0:
        # No row to attend: every entry reads as zeros, and so does every token's
        # output.  A tensor map cannot describe an empty cache.  A zero
        # max_seq_len bounds every seq_lens entry at 0: no token attends an entry.
        return out.zero_()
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
        "scale_log2": scale * LOG2E,
        # The kernels size each split from topk; seq_lens <= max_seq_len, so
        # no token attends past it, and the splits take the plan's tiles.
        "topk": min(top_k, -(-int(max_seq_len) // 4) * 4),
        "index_stride": top_k,
        "seq_q": q_len,
        "num_splits": r.splits,
        "num_whole": r.whole,
    }
    _launch(
        r.decode,
        values,
        (ITEM_CTAS * r.items, 1, 1),
        enable_pdl=bool(enable_pdl),
        device_index=device_index,
    )
    if r.merge:
        # The split tokens only: pieces from token ``whole`` on, into their rows
        # of out; one CTA per (split token, head).
        rows = r.whole * r.splits * HEADS
        merge_values = {
            "partial_O": part_o[rows * LATENT :],
            "partial_lse": part_lse[rows:],
            "O": out.view(tokens, HEADS, LATENT)[r.whole :],
            "num_heads": HEADS,
            "num_splits": r.splits,
        }
        _launch(
            MERGE,
            merge_values,
            (tokens - r.whole, HEADS, 1),
            enable_pdl=True,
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
    if sparse_mla_top_k < 1 or sparse_mla_top_k % 4 or sparse_mla_top_k > MAX_TOP_K:
        return (
            "a positive sparse_mla_top_k that is a multiple of 4 of at most "
            f"{MAX_TOP_K}, got {sparse_mla_top_k}"
        )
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
    return MERGE.target_for(torch.cuda.get_device_capability(index)) is not None


__all__ = [
    "DSM_SPLITS",
    "HEADS",
    "MERGE",
    "MIN_SPLIT_SAVING",
    "PERSISTENT",
    "SPLIT",
    "Route",
    "device_target",
    "is_supported",
    "max_active_clusters",
    "plan",
    "route",
    "rubin_dsv32_sparse_mla_decode",
    "sm_count",
    "split_count",
    "toolkit_reason",
    "unsupported_reason",
    "workspace_bytes",
]
