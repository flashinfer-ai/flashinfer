# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.

"""APIs of the SDSA (Simplified DSA) indexer, which scores keys with one query
head and no head weights. These APIs score its keys, select the keys that score
above a threshold, set the thresholds from a key sample, write the Top-K keys of
the selection, and quantize its keys and queries to NVFP4."""

import functools
from typing import Optional, cast

import torch

from ..api_logging import flashinfer_api
from ..cute_dsl.availability import is_cute_dsl_experimental_available
from ..trace.templates.sdsa import (
    gather_key_sample_trace,
    indexer_scores_trace,
    indexer_threshold_select_trace,
    quantize_write_index_qk_nvfp4_trace,
    thresholds_from_sample_trace,
    top_k_from_candidates_trace,
)
from ..utils import get_compute_capability, get_device_sm_count


@flashinfer_api(trace=indexer_scores_trace)
def indexer_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lengths: torch.Tensor,
    *,
    requests: torch.Tensor,
    scores: torch.Tensor,
    query_scales: Optional[torch.Tensor] = None,
    key_scales: Optional[torch.Tensor] = None,
) -> None:
    """Compute FP32 scores of query rows against their request's paged keys.

    This is :func:`fp8_paged_mqa_logits` for an indexer with one query head.
    With one head there is no head weight and no ReLU, so a score is the plain
    dot product of a query row and a key. Query rows come in groups of 1 to 8
    consecutive rows, such as a decode step's token and its draft tokens.
    It runs as one launch without host synchronization, so it can be captured in a
    CUDA graph (run it once before capture to compile it). Queries, keys, pages and lengths can change between replays.
    On SM10x it runs a CuTe DSL kernel. On SM90 a CUDA kernel scores NVFP4 keys
    when query rows are packed, query and key values 16-byte aligned, and their
    scales 8-byte aligned; a Triton kernel scores the other NVFP4 layouts and BF16
    and FP8 keys, with the same arithmetic. On other GPUs Triton scores BF16 keys.

    Parameters
    ----------
    query : torch.Tensor
        BF16 or FP8 (float8_e4m3fn) ``[rows, 128]``, or NVFP4 uint8 ``[rows, 64]``
        (E2M1 values, two to a byte). The keys have the same format.
    key_cache : torch.Tensor
        BF16 or FP8 ``[pages, 64, 128]``, or NVFP4 uint8 ``[pages, 64, 64]``. Pages
        can be any multiple of 16 bytes apart, such as views of one cache that holds
        each page's keys and then their scales.
    block_table : torch.Tensor
        int32 ``[requests, blocks]``: each request's pages of 64 keys. Only pages
        below a group's length are read.
    context_lengths : torch.Tensor
        int32 ``[groups]``: each group's number of keys. On Triton and SM90
        CUDA, lengths above the score width are clamped to that width.
    requests : torch.Tensor
        int32 ``[groups]``: each group's request, a row of ``block_table``. A
        group of length 0 reads nothing, so its entry can hold any value.
    scores : torch.Tensor
        float32 ``[rows, max_context]``, output: ``scores[q, k]`` is the dot
        product of query row ``q`` with key ``k``, for ``k`` below its group's
        length. Later entries are not written. ``max_context`` sizes the grid,
        and the block table must cover it.
    query_scales : torch.Tensor, optional
        E4M3 ``[rows, 8]`` for NVFP4 queries, a scale per 16 values. None for
        BF16 and FP8.
    key_scales : torch.Tensor, optional
        E4M3 ``[pages, 64, 8]`` for NVFP4 keys, paged like the keys. Pages can
        be any multiple of 8 bytes apart. None for BF16 and FP8.
    """
    from .shapes import MAX_ROWS, PAGE

    max_context = scores.shape[1]
    batch, width = requests.shape[0], block_table.shape[1]
    if min(batch, max_context, key_cache.shape[0], width) <= 0:
        raise ValueError("queries, keys, scores and the block table must be nonempty")
    rows = scores.shape[0] // batch
    if not 1 <= rows <= MAX_ROWS or rows * batch != scores.shape[0]:
        raise ValueError(f"each request must serve 1 to {MAX_ROWS} query rows")
    if query.shape[0] != scores.shape[0] or context_lengths.shape[0] != batch:
        raise ValueError("Mismatched query rows, scores, lengths or requests")
    if max_context > PAGE * width:
        raise ValueError("The block table must cover the context capacity")
    major = get_compute_capability(query.device)[0]
    if major != 10:
        # The CuTe scorer needs SM10x (tcgen05); elsewhere a Triton kernel scores
        # BF16 keys, and on SM90 FP8 keys too: one program per request group and
        # 64-key page. SM90 NVFP4 runs a CUDA kernel (mma.sync, keys decoded in
        # registers).
        fmt = _key_format(query, query_scales, key_cache, key_scales)
        if fmt != "bf16" and major != 9:
            raise ValueError(
                "Off SM10x and SM90, queries and keys must be BF16 (FP8 and NVFP4 "
                "need SM10x or SM90)"
            )
        if scores.dtype != torch.float32 or any(
            t.dtype != torch.int32 for t in (block_table, context_lengths, requests)
        ):
            raise ValueError(
                "scores must be float32, and the block table, lengths and requests "
                "int32"
            )
        strides = (
            query.stride(1),
            key_cache.stride(2),
            scores.stride(1),
            block_table.stride(1),
            context_lengths.stride(0),
            requests.stride(0),
        )
        if strides != (1,) * len(strides) or not _scales_are_rows(
            query_scales, key_scales
        ):
            raise ValueError(
                "Queries, keys, scores, lengths, requests and the block table "
                "must have contiguous rows"
            )
        if (
            fmt == "nvfp4"
            and major == 9
            and _sm90_cuda_fits(query, query_scales, key_cache, key_scales)
        ):
            _sm90_module().score_nvfp4(
                query,
                query_scales,
                key_cache,
                key_scales,
                block_table,
                context_lengths,
                requests,
                scores,
            )
            return
        from .indexer_triton import sdsa_scorer_kernel

        query_scales, key_scales, key_scale_stride = _scale_args(
            query_scales, key_scales, key_cache
        )
        # Keep BF16's page-level parallelism for short decode, including
        # graph replays whose live lengths are much smaller than the capacity.
        pages = 1 if fmt == "bf16" else 8
        with torch.cuda.device(query.device):
            sdsa_scorer_kernel[(batch, -(-max_context // (PAGE * pages)))](
                query,
                query.stride(0),
                query_scales,
                key_cache,
                key_cache.stride(0),
                key_cache.stride(1),
                key_scales,
                key_scale_stride,
                block_table,
                block_table.stride(0),
                context_lengths,
                requests,
                scores,
                scores.stride(0),
                max_context,
                ROWS=rows,
                FMT=fmt,
                PAGES=pages,
            )
        return
    if not is_cute_dsl_experimental_available():
        raise RuntimeError("indexer_scores needs CuTe DSL 4.7 or newer")
    from .indexer_sm100 import CTAS_PER_SM, TILE, TILES_PER_CTA

    # CTAs per request group: two per SM in all, and enough that a CTA's run over
    # the whole capacity fits the TILES_PER_CTA tiles whose pages it stages (the
    # lengths stay on the device). CTAs past a group's length exit right away.
    key_tiles = (max_context + TILE - 1) // TILE
    runs = -(-key_tiles // TILES_PER_CTA)
    workers = max(CTAS_PER_SM * get_device_sm_count(query.device) // batch, runs, 1)
    keys = (query, query_scales, key_cache, key_scales)
    tables = (context_lengths, requests, block_table)
    outputs = (None, None, None, None, scores)
    _score("decode", rows, keys, (*tables, *outputs, max_context, workers, 0, 0))


# The key formats by dtype: uint8 holds NVFP4's E2M1 values, two to a byte.
FORMATS = {torch.bfloat16: "bf16", torch.float8_e4m3fn: "fp8", torch.uint8: "nvfp4"}


def _score(mode: str, rows: int, keys: tuple, args: tuple) -> None:
    """Check the key format, then run the scorer in `mode` for `rows` query rows
    per job. `keys` is (query, query_scales, key_cache, key_scales), and `args`
    holds the kernel's other arguments."""
    from ..cute_dsl.launch import argument_kind, compiled
    from . import indexer_sm100
    from .indexer_sm100 import DIM, PACKED_DIM, SCALES_PER_KEY

    query, query_scales, key_cache, key_scales = keys
    fmt = _key_format(*keys)
    nvfp4 = fmt == "nvfp4"
    dim = PACKED_DIM if nvfp4 else DIM  # elements of key_cache's dtype per key
    if (
        key_cache.stride()[1:] != (dim, 1)
        or nvfp4
        and key_scales.stride()[1:] != (SCALES_PER_KEY, 1)
    ):
        raise ValueError("A page's keys and their scales must be contiguous rows")
    # The kernel compiles for 16-byte aligned key pages (TMA) and 8-byte aligned
    # scale pages (cute_dsl.launch.argument_kind).
    if key_cache.stride(0) * key_cache.element_size() % 16 or (
        nvfp4 and key_scales.stride(0) % 8
    ):
        raise ValueError(
            "Key pages must be a multiple of 16 bytes apart, and scale pages of 8"
        )
    if get_compute_capability(query.device)[0] != 10:
        raise ValueError("Single-head paged MQA kernels require SM10x")
    tensors = (query, query_scales, *args)
    if not all(t.is_contiguous() for t in tensors if isinstance(t, torch.Tensor)):
        raise ValueError("Queries, lengths, tables and outputs must be contiguous")
    args = (*keys, *args)
    function = compiled(
        indexer_sm100.scorers(mode, rows, fmt),
        "sdsa_indexer",
        f"{mode}_{rows}_{fmt}",
        (),
        query.device,
        tuple(map(argument_kind, args)),
        (indexer_sm100.__file__,),
    )
    function(*args)


def _key_format(
    query: torch.Tensor,
    query_scales: Optional[torch.Tensor],
    key_cache: torch.Tensor,
    key_scales: Optional[torch.Tensor],
) -> str:
    """Check that queries and keys share one format, with the shapes and scales
    it takes, and return it: "bf16", "fp8" or "nvfp4"."""
    from .shapes import DIM, PAGE

    packed_dim, scales_per_key = DIM // 2, DIM // 16
    fmt = FORMATS.get(key_cache.dtype)
    if fmt is None or query.dtype != key_cache.dtype:
        raise ValueError(
            "Queries and keys must be both BF16, both FP8 (float8_e4m3fn) or both "
            "NVFP4 (uint8)"
        )
    nvfp4 = fmt == "nvfp4"
    if nvfp4 != (key_scales is not None) or nvfp4 != (query_scales is not None):
        raise ValueError("NVFP4 keys and queries need scales, BF16 and FP8 ones none")
    dim = packed_dim if nvfp4 else DIM  # elements of key_cache's dtype per key
    if query.shape[1] != dim or key_cache.shape[1:] != (PAGE, dim):
        raise ValueError(
            f"Keys must be [pages, {PAGE}, {dim}] and queries [rows, {dim}]"
        )
    if nvfp4 and (
        key_scales.shape != (key_cache.shape[0], PAGE, scales_per_key)
        or query_scales.shape != (query.shape[0], scales_per_key)
    ):
        raise ValueError(
            f"Scales must be [pages, {PAGE}, {scales_per_key}] and [rows, {scales_per_key}]"
        )
    scale_dtypes = (torch.float8_e4m3fn, torch.uint8)
    if nvfp4 and (
        key_scales.dtype not in scale_dtypes or query_scales.dtype not in scale_dtypes
    ):
        raise ValueError("NVFP4 scales must be float8_e4m3fn, or their uint8 bytes")
    return fmt


def _scales_are_rows(*scales: Optional[torch.Tensor]) -> bool:
    """NVFP4 scales hold each query's or key's 8 scales in one contiguous row."""
    return all(t is None or t.stride()[-2:] == (8, 1) for t in scales)


def _scale_args(
    query_scales: Optional[torch.Tensor],
    key_scales: Optional[torch.Tensor],
    key_cache: torch.Tensor,
) -> tuple:
    """The Triton kernels' scale arguments: the scales as bytes and the key
    scales' page stride; BF16 and FP8 pass the key cache, never read."""
    if key_scales is None:
        return key_cache, key_cache, 0
    return (
        query_scales.view(torch.uint8),
        key_scales.view(torch.uint8),
        key_scales.stride(0),
    )


@flashinfer_api(trace=indexer_threshold_select_trace)
def indexer_threshold_select(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    row_ends: torch.Tensor,
    tile_requests: torch.Tensor,
    block_table: torch.Tensor,
    *,
    thresholds: torch.Tensor,
    counters: torch.Tensor,
    candidates: torch.Tensor,
    max_context: int,
    top_k: int,
    query_scales: Optional[torch.Tensor] = None,
    key_scales: Optional[torch.Tensor] = None,
    arrivals: Optional[torch.Tensor] = None,
    ranges: Optional[torch.Tensor] = None,
    skip_dense_rows: bool = False,
) -> None:
    """Select the keys that score above each query row's threshold, in one pass
    over the row's paged keys and without writing its scores.

    A key that scores above its row's threshold is a candidate, and one that
    scores neither above nor below it (equal, or NaN) is a tie. Each is counted
    and stored as a ``(key index, score bits)`` pair in the row's candidate or
    tie slots, its score less the threshold where that is exact (scores at most
    twice it), which keeps their order. A row fits when its candidates fit
    ``capacity`` and, with at most ``top_k`` ties, reach
    ``min(row_ends[r], top_k)``. Its exact Top-``top_k`` keys are then among its
    slots, and a threshold at or a little below its ``top_k``-th largest score
    makes it fit.

    With ``arrivals`` and ``ranges``, and a ``capacity`` of at least
    ``top_k - 1``, every row's Top-K is exact. The threshold only determines
    how often a repair runs: on SM10x, the last CTA of a query tile
    to finish sweeps the tile again for each row that does not fit, and selects
    it again at its radix-selected ``min(row_ends[r], top_k)``-th largest score,
    in the same launch. It runs without host synchronization, so it can be
    captured in a CUDA graph (run it once before capture to compile it). On SM90
    the sweep uses CUDA wgmma for NVFP4 with packed query rows, 16-byte
    aligned values, and 8-byte aligned scales. Other layouts use Triton.
    With ``ranges``, a second launch repairs rows that miss. NVFP4
    uses a cooperative CUDA launch if the stream can host the grid.
    Other cases use one Triton CTA per query tile.

    Parameters
    ----------
    query : torch.Tensor
        As in :func:`indexer_scores`, in tiles of 128 rows.
    key_cache : torch.Tensor
        As in :func:`indexer_scores`.
    row_ends : torch.Tensor
        int32 ``[rows]``: row ``r`` sees keys below ``row_ends[r]``.
    tile_requests : torch.Tensor
        int32 ``[tiles]``: each query tile's request, a row of ``block_table``.
    block_table : torch.Tensor
        int32 ``[requests, blocks]``: each request's pages of 64 keys.
    thresholds : torch.Tensor
        float32 ``[rows]``: each row's threshold. A repaired row gets its new
        threshold.
    counters : torch.Tensor
        int32 ``[rows, 2]``, zeroed by the caller: each row's candidate and tie
        counts.
    candidates : torch.Tensor
        int32 ``[rows, top_k + capacity, 2]``, output: the ``n``-th candidate at
        ``top_k + n`` if ``n < capacity``, the ``n``-th tie at
        ``top_k - 1 - n`` if ``n < top_k``. Slot order is unspecified.
    max_context : int
        The most keys a row sees. It sizes the grid, and the block table must
        cover it.
    top_k : int
        The number of tie slots.
    query_scales, key_scales : torch.Tensor, optional
        NVFP4 scales, as in :func:`indexer_scores`.
    arrivals : torch.Tensor, optional
        int32 ``[tiles]``: zeroed once, and left zeroed by every call.
    ranges : torch.Tensor, optional
        int32 ``[2, rows]``, output: the range of slots holding each row's
        candidates and ties. If a row has at most ``top_k`` valid keys, its
        counters and the range encoding are unspecified across architectures.
        Pass the ranges to :func:`top_k_from_candidates`. Other slots are
        unspecified.
    skip_dense_rows : bool
        With ``arrivals`` and ``ranges`` on SM90, skip scoring rows with at most
        ``top_k`` valid keys. For this option, ``top_keys`` in
        :func:`top_k_from_candidates` must have at least ``top_k`` columns.
    """
    from .shapes import COUNTERS, PAGE, TILE

    tiles, width = tile_requests.shape[0], block_table.shape[1]
    key_tiles = (max_context + TILE - 1) // TILE
    if min(tiles, key_cache.shape[0], width, key_tiles) <= 0:
        raise ValueError("queries, keys, the block table and context must be nonempty")
    per_row = {t.shape[0] for t in (query, row_ends, thresholds, counters, candidates)}
    if per_row != {tiles * TILE}:
        raise ValueError(f"Mismatched query rows ({TILE} per tile) and per-row outputs")
    if counters.shape[1:] != (COUNTERS,) or candidates.shape[2:] != (2,):
        raise ValueError(
            f"counters must be [rows, {COUNTERS}] and candidates [rows, slots, 2]"
        )
    int32 = (row_ends, tile_requests, block_table, counters, candidates)
    if any(t.dtype != torch.int32 for t in int32) or thresholds.dtype != torch.float32:
        raise ValueError(
            "row_ends, tile_requests, block_table, counters and candidates must be "
            "int32, and thresholds float32"
        )
    if max_context > PAGE * width:
        raise ValueError("The block table must cover the context capacity")
    if (arrivals is None) != (ranges is None):
        raise ValueError("The repair takes both arrivals and ranges")
    if ranges is not None and (
        arrivals.shape[0] < tiles
        or ranges.shape != (2, tiles * TILE)
        or {arrivals.dtype, ranges.dtype} != {torch.int32}
    ):
        raise ValueError(
            "arrivals must hold a count per tile and ranges [2, rows], both int32"
        )
    if not 0 <= top_k < candidates.shape[1]:
        raise ValueError(
            "candidates must hold the top_k tie slots and at least one more"
        )
    if ranges is not None and candidates.shape[1] - top_k < top_k - 1:
        raise ValueError("The repair needs candidate slots for top_k - 1 keys")
    keys = (query, query_scales, key_cache, key_scales)
    tables = (row_ends, tile_requests, block_table)
    outputs = (thresholds, counters, arrivals, ranges, candidates)
    if get_compute_capability(query.device)[0] == 9:
        # Use the inputs' device and its current stream.
        with torch.cuda.device(query.device):
            _select_sm90(keys, tables, outputs, max_context, top_k, skip_dense_rows)
        return
    if not is_cute_dsl_experimental_available():
        raise RuntimeError("Threshold select needs CuTe DSL 4.7 or newer")
    from .indexer_sm100 import (
        SELECT_CTAS_PER_TILE,
        SELECT_MIN_TILES,
        SELECT_TILES_PER_CTA,
    )

    # CTAs per query tile: enough that each CTA's run stays within
    # SELECT_TILES_PER_CTA, and at least SELECT_CTAS_PER_TILE while each keeps
    # SELECT_MIN_TILES key tiles, since one CTA per SM leaves the SM idle on
    # short contexts. Rounded up to whole waves (every SM the same number of
    # CTAs) and shared out so the first `wide` query tiles get one CTA more.
    sms = get_device_sm_count(query.device)
    runs = max(
        -(-key_tiles // SELECT_TILES_PER_CTA),
        min(SELECT_CTAS_PER_TILE, key_tiles // SELECT_MIN_TILES),
    )
    workers, wide = divmod(sms * -(-tiles * runs // sms), tiles)
    _score("select", TILE, keys, (*tables, *outputs, max_context, workers, wide, top_k))


def _select_sm90(
    keys: tuple,
    tables: tuple,
    outputs: tuple,
    max_context: int,
    top_k: int,
    skip_dense_rows: bool,
) -> None:
    """indexer_threshold_select on SM90: a sweep in which the CTAs of each query
    tile share its key tiles and reserve slots by atomic adds (CUDA for NVFP4,
    one CTA per SM; Triton otherwise), then, with `ranges`, the repair. For
    NVFP4, the sweep's last CTA of each tile stores its rows' ranges and flags
    the tile in `arrivals` if a row misses, and a cooperative CUDA launch
    repairs the flagged tiles. Otherwise, a Triton CTA per query tile repairs
    the rows that miss and stores every row's range."""
    from .indexer_triton import sdsa_repair_kernel, sdsa_select_kernel
    from .shapes import CTAS_PER_SM

    query, query_scales, key_cache, key_scales = keys
    row_ends, tile_requests, block_table = tables
    thresholds, counters, arrivals, ranges, candidates = outputs
    fmt = _key_format(*keys)
    tensors = (query_scales, row_ends, tile_requests, *outputs)
    if not all(t.is_contiguous() for t in tensors if isinstance(t, torch.Tensor)):
        raise ValueError(
            "Query scales, lengths, requests and outputs must be contiguous"
        )
    if query.stride(1) != 1 or key_cache.stride(2) != 1 or block_table.stride(1) != 1:
        raise ValueError("Queries, keys and the block table must have contiguous rows")
    if not _scales_are_rows(key_scales):
        raise ValueError("A page's keys and their scales must be contiguous rows")
    tiles, sms = tile_requests.shape[0], get_device_sm_count(query.device)
    # Both sweeps store (key, score) pairs as 8-byte words: the view rejects a
    # candidate buffer that is not 8-byte aligned, before any launch.
    pairs = candidates.view(torch.int64)
    cuda = fmt == "nvfp4" and _sm90_cuda_fits(
        query, query_scales, key_cache, key_scales
    )
    # Skipping scores is safe only if the downstream output fits all these keys.
    dense = top_k if ranges is not None and skip_dense_rows else 0
    slots = candidates.shape[1]
    cuda_repair = False
    if cuda:
        module = _sm90_module()
        cuda_repair = (
            ranges is not None
            and top_k > 0
            and module.can_repair_nvfp4(query, candidates, sms)
        )
        # One CTA per SM: CTAs per query tile split each tile's 128-key steps
        # (at most 512 steps each, the page indices a CTA stages).
        steps = -(-max_context // 128)
        workers = max(-(-steps // 512), min(steps, sms // tiles))
        module.select_nvfp4(
            query,
            query_scales,
            key_cache,
            key_scales,
            row_ends,
            tile_requests,
            block_table,
            thresholds,
            counters,
            candidates,
            arrivals if cuda_repair else None,
            ranges if cuda_repair else None,
            max_context,
            top_k,
            dense,
            workers,
        )
        if ranges is None:
            return
    if cuda_repair:  # one CTA per SM, after the sweep classified the rows
        module.repair_nvfp4(
            query,
            query_scales,
            key_cache,
            key_scales,
            row_ends,
            tile_requests,
            block_table,
            thresholds,
            counters,
            candidates,
            arrivals,
            ranges,
            max_context,
            top_k,
            sms,
        )
        return
    query_scales, key_scales, key_scale_stride = _scale_args(
        query_scales, key_scales, key_cache
    )
    args = (
        query,
        query.stride(0),
        query_scales,
        key_cache,
        key_cache.stride(0),
        key_cache.stride(1),
        key_scales,
        key_scale_stride,
        row_ends,
        tile_requests,
        block_table,
        block_table.stride(0),
        thresholds,
        counters,
        pairs,
    )
    if not cuda:
        # CTAS_PER_SM per SM over all tiles, at most a 32-key step each.
        steps = -(-max_context // 32)
        workers = max(1, min(steps, -(-CTAS_PER_SM * sms // tiles)))
        sdsa_select_kernel[(tiles, workers)](
            *args, slots, max_context, workers, top_k, dense, FMT=fmt, num_warps=4
        )
    if ranges is not None:
        sdsa_repair_kernel[(tiles,)](
            *args,
            ranges,
            ranges.shape[1],
            slots,
            max_context,
            top_k,
            dense,
            FMT=fmt,
            num_warps=8,
        )


@functools.cache
def _sm90_module():
    from ..jit.sdsa_indexer import gen_sdsa_indexer_sm90_module

    return gen_sdsa_indexer_sm90_module().build_and_load()


def _sm90_cuda_fits(
    query: torch.Tensor,
    query_scales: torch.Tensor,
    key_cache: torch.Tensor,
    key_scales: torch.Tensor,
) -> bool:
    """The SM90 CUDA kernels read packed query rows and a key's values in
    16-byte loads, and a query's or key's scales in loads of up to 8 bytes."""
    return (
        query.stride(0) == query.shape[1]
        and query.data_ptr() % 16 == 0
        and query_scales.data_ptr() % 8 == 0
        and key_cache.data_ptr() % 16 == 0
        and key_cache.stride(0) % 16 == 0
        and key_cache.stride(1) % 16 == 0
        and key_scales.data_ptr() % 8 == 0
        and key_scales.stride(0) % 8 == 0
    )


@flashinfer_api(trace=top_k_from_candidates_trace)
def top_k_from_candidates(
    candidates: torch.Tensor,
    ranges: torch.Tensor,
    *,
    top_keys: torch.Tensor,
    block_table: Optional[torch.Tensor] = None,
    tile_requests: Optional[torch.Tensor] = None,
) -> None:
    """Write each query row's exact Top-K keys from the candidates and ties that
    :func:`indexer_threshold_select` stored in its range of slots, as key
    positions or, with ``block_table``, as cache slots.

    The select stores scores that keep the order of the row's scores, so the
    keys of the row's ``top_k`` largest stored scores are the keys of its
    ``top_k`` largest scores. A CTA takes a row: it finds the ``top_k``-th
    largest score from counts of the score bits, then writes the keys above it
    and those equal to it. It runs as one launch without host synchronization,
    so it can be captured in a CUDA graph (run it once before capture to compile
    it).

    Parameters
    ----------
    candidates : torch.Tensor
        int32 ``[rows, slots, 2]``: the select's (key, score bits) pairs.
    ranges : torch.Tensor
        int32 ``[2, rows]``: the select's ranges, the first and past-last slot
        of each row's pairs. A first slot below 0 marks a row whose
        scores were omitted by the SM90 select. It gets keys 0 to
        ``ranges[1, r] - 1``, which must fit in ``top_keys``.
    top_keys : torch.Tensor
        int32 ``[rows, top_k]``, output: the keys of the row's ``top_k``
        largest scores, in no set order, and any of those equal to the
        ``top_k``-th. A row of at most ``top_k`` pairs gets all its keys, then
        -1.
    block_table, tile_requests : torch.Tensor, optional
        int32 ``[requests, blocks]`` pages of PAGE (64) keys and int32
        ``[tiles]`` each 128-row tile's request, as in
        :func:`indexer_threshold_select`. With them, key ``k`` of a row of
        request ``q`` is written as its cache slot
        ``block_table[q, k // 64] * 64 + k % 64``. Padding stays -1.
        Each ``tile_requests`` entry must index a row in ``block_table``.
        The table must cover all selected keys. Each page ID must be
        nonnegative and ``page_id * 64 + 63`` must fit in int32.
    """
    if not is_cute_dsl_experimental_available():
        raise RuntimeError("top_k_from_candidates needs CuTe DSL 4.7 or newer")
    from ..cute_dsl.launch import argument_kind, launch
    from ..topk_varlen.kernels import block_scan
    from . import indexer_sm100
    from .indexer_sm100 import TOP_K_THREADS

    rows = candidates.shape[0]
    if (
        candidates.shape[2:] != (2,)
        or ranges.shape != (2, rows)
        or top_keys.dim() != 2
        or top_keys.shape[0] != rows
    ):
        raise ValueError(
            "candidates must be [rows, slots, 2], ranges [2, rows], and "
            "top_keys [rows, top_k]"
        )
    args = (candidates, ranges, top_keys)
    if not all(t.dtype == torch.int32 and t.is_contiguous() for t in args):
        raise ValueError("candidates, ranges and top_keys must be contiguous int32")
    if (block_table is None) != (tile_requests is None):
        raise ValueError("Cache slots take both block_table and tile_requests")
    if block_table is not None and (
        block_table.dim() != 2
        or block_table.stride(1) != 1
        or tile_requests.shape != (-(-rows // 128),)
        or not tile_requests.is_contiguous()
        or {block_table.dtype, tile_requests.dtype} != {torch.int32}
    ):
        raise ValueError(
            "block_table must be int32 [requests, blocks] with contiguous rows, "
            "and tile_requests contiguous int32 [ceil(rows / 128)]"
        )
    if block_table is not None:
        _, _, alignment, _ = cast(
            tuple[torch.dtype, int, int, bool], argument_kind(block_table)
        )
        row_bytes = block_table.stride(0) * block_table.element_size()
        if block_table.data_ptr() % alignment or row_bytes % alignment:
            raise ValueError(f"block_table rows must be {alignment}-byte aligned")
    if top_keys.shape[1] >= 1 << 16:
        raise ValueError("top_k must be below 65536")
    if rows and top_keys.shape[1]:
        launch(
            indexer_sm100.candidate_top_k_kernel,
            (rows, 1),
            TOP_K_THREADS,
            (*args, block_table, tile_requests),
            (),
            module="sdsa_top_k",
            key_files=(indexer_sm100.__file__, block_scan.__file__),
        )


@flashinfer_api(trace=quantize_write_index_qk_nvfp4_trace)
def quantize_write_index_qk_nvfp4(
    key: torch.Tensor,
    slots: torch.Tensor,
    query: torch.Tensor,
    query_rows: torch.Tensor,
    *,
    key_cache: torch.Tensor,
    key_scales: torch.Tensor,
    packed_query: torch.Tensor,
    query_scales: torch.Tensor,
) -> None:
    """Quantize indexer keys and queries to NVFP4 in one launch: the keys into a
    paged key cache and the queries into rows, the layouts
    :func:`indexer_scores` reads.

    Each key and query gets one E4M3 scale per 16 values: their amax over 6.
    There is no per-tensor global scale, so queries and keys are quantized the
    same way. Write all keys of a cache at the same scale: do not scale them by
    a factor that changes between calls, or their scores stop being comparable.
    Values above 2688 in magnitude saturate.

    It runs as one launch without host synchronization, so it can be captured
    in a CUDA graph (run it once before capture to compile it).

    Parameters
    ----------
    key : torch.Tensor
        BF16 or FP16 ``[tokens, 128]``.
    slots : torch.Tensor
        int64 ``[tokens]``: each key's cache slot ``s``. Negative slots are
        skipped.
    query : torch.Tensor
        BF16 or FP16 ``[queries, 128]``.
    query_rows : torch.Tensor
        int64 ``[queries]``: each query's row ``r``. Negative rows are skipped.
    key_cache : torch.Tensor
        uint8 ``[pages, 64, 64]``, output: a key's 64 packed E2M1 bytes go to
        ``key_cache[s // 64, s % 64]``.
    key_scales : torch.Tensor
        float8_e4m3fn ``[pages, 64, 8]``, output: a key's 8 scales go to
        ``key_scales[s // 64, s % 64]``.
    packed_query : torch.Tensor
        uint8 ``[rows, 64]``, output: a query's 64 packed E2M1 bytes go to row
        ``r``.
    query_scales : torch.Tensor
        float8_e4m3fn ``[rows, 8]``, output: a query's 8 scales go to row ``r``.
    """
    from .shapes import DIM, PAGE, TILE

    PACKED_DIM, SCALES_PER_KEY = DIM // 2, DIM // 16

    if (
        key.shape[1:] != (DIM,)
        or query.shape[1:] != (DIM,)
        or slots.shape[0] < key.shape[0]
        or query_rows.shape[0] < query.shape[0]
    ):
        raise ValueError(
            f"Keys and queries must be [tokens, {DIM}], with a slot or row each"
        )
    if (
        key_cache.shape[1:] != (PAGE, PACKED_DIM)
        or key_scales.shape != (key_cache.shape[0], PAGE, SCALES_PER_KEY)
        or packed_query.shape[1:] != (PACKED_DIM,)
        or query_scales.shape != (packed_query.shape[0], SCALES_PER_KEY)
    ):
        raise ValueError(
            f"key_cache must be [pages, {PAGE}, {PACKED_DIM}] and key_scales "
            f"[pages, {PAGE}, {SCALES_PER_KEY}]; packed_query [rows, {PACKED_DIM}] "
            f"and query_scales [rows, {SCALES_PER_KEY}]"
        )
    scale_dtypes = (torch.float8_e4m3fn, torch.uint8)
    if (
        key.dtype not in (torch.bfloat16, torch.float16)
        or query.dtype not in (torch.bfloat16, torch.float16)
        or {slots.dtype, query_rows.dtype} != {torch.int64}
        or {key_cache.dtype, packed_query.dtype} != {torch.uint8}
        or key_scales.dtype not in scale_dtypes
        or query_scales.dtype not in scale_dtypes
    ):
        raise ValueError(
            "key and query must be BF16 or FP16, slots and query_rows int64, "
            "key_cache and packed_query uint8, and the scales float8_e4m3fn"
        )
    major = get_compute_capability(key.device)[0]
    if major not in (9, 10):
        raise ValueError("quantize_write_index_qk_nvfp4 requires SM10x or SM90")
    rows = key.shape[0] + query.shape[0]
    if rows and major == 9:  # SM90 has no E2M1 conversion: Triton rounds itself
        from .indexer_triton import sdsa_quantize_kernel

        if (
            key.stride(1) != 1
            or query.stride(1) != 1
            or slots.stride(0) != 1
            or query_rows.stride(0) != 1
            or key_cache.stride()[1:] != (PACKED_DIM, 1)
            or key_scales.stride()[1:] != (SCALES_PER_KEY, 1)
            or not packed_query.is_contiguous()
            or not query_scales.is_contiguous()
        ):
            raise ValueError("Keys, queries and their outputs must be contiguous rows")
        # One row per warp shortens the decode critical path. Keep the larger
        # tiles for throughput once there are enough rows to fill the GPU.
        block = 4 if rows <= 1024 else 16
        with torch.cuda.device(key.device):
            sdsa_quantize_kernel[(-(-rows // block),)](
                key,
                key.stride(0),
                slots,
                key.shape[0],
                query,
                query.stride(0),
                query_rows,
                query.shape[0],
                key_cache,
                key_cache.stride(0),
                key_scales.view(torch.uint8),
                key_scales.stride(0),
                packed_query,
                query_scales.view(torch.uint8),
                BLOCK=block,
            )
    elif rows:
        if not is_cute_dsl_experimental_available():
            raise RuntimeError(
                "quantize_write_index_qk_nvfp4 needs CuTe DSL 4.7 or newer"
            )
        from ..cute_dsl.launch import launch
        from . import indexer_sm100
        from .indexer_sm100 import WRITE_ROWS_PER_CTA

        args = (key, slots, query, query_rows, key_cache, key_scales)
        launch(
            indexer_sm100.index_qk_write_kernel,
            (-(-rows // WRITE_ROWS_PER_CTA), 1),
            TILE,
            (*args, packed_query, query_scales),
            (),
            module="sdsa_indexer",
            key_files=(indexer_sm100.__file__,),
        )


@flashinfer_api(trace=gather_key_sample_trace)
def gather_key_sample(
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    offsets: torch.Tensor,
    sample_ends: torch.Tensor,
    *,
    sample_keys: torch.Tensor,
    samples_per_run: int,
    pages_per_run: int,
    key_scales: Optional[torch.Tensor] = None,
    sample_scales: Optional[torch.Tensor] = None,
) -> None:
    """Copy a strided random sample of each request's paged keys into dense
    sample rows, whose scores give thresholds for
    :func:`indexer_threshold_select`.

    Viewed as 64-key pages (``sample_keys.view(-1, 64, d)``), the sample can be
    scored by :func:`indexer_scores`. It runs as one launch
    without host synchronization, so it can be captured in a CUDA graph.

    Parameters
    ----------
    key_cache : torch.Tensor
        As in :func:`indexer_scores`.
    block_table : torch.Tensor
        int32 ``[requests, blocks]``: each request's pages of 64 keys.
    offsets : torch.Tensor
        uint8 ``[capacity]``: sample slot ``s`` takes the key at ``offsets[s]``
        (below ``64 * pages_per_run``) into run ``s // samples_per_run``.
    sample_ends : torch.Tensor
        int32 ``[requests]``: each request's number of samples. Later slots are
        left as they are.
    sample_keys : torch.Tensor
        BF16 or FP8 ``[requests, capacity, 128]``, or NVFP4 uint8 ``[..., 64]``,
        output, ``capacity`` a multiple of 128.
    samples_per_run : int
        Samples per run of ``pages_per_run`` pages.
    pages_per_run : int
        Pages per run.
    key_scales : torch.Tensor, optional
        NVFP4 key scales, as in :func:`indexer_scores`.
    sample_scales : torch.Tensor, optional
        ``[requests, capacity, 8]``, output: the sampled keys' NVFP4 scales.
    """
    if not is_cute_dsl_experimental_available():
        raise RuntimeError("gather_key_sample needs CuTe DSL 4.7 or newer")
    from ..cute_dsl.launch import launch
    from . import indexer_sm100
    from .indexer_sm100 import PAGE, SCALES_PER_KEY, TILE

    requests, capacity, width = sample_keys.shape
    if capacity % TILE or (key_scales is None) != (sample_scales is None):
        raise ValueError(
            f"Sample rows hold whole {TILE}-key tiles, with scales if NVFP4"
        )
    # The kernel writes SCALES_PER_KEY scales to every slot below a sample end.
    if key_scales is not None and (
        key_scales.shape != (key_cache.shape[0], PAGE, SCALES_PER_KEY)
        or sample_scales.shape != (requests, capacity, SCALES_PER_KEY)
    ):
        raise ValueError(
            f"Scales must be [pages, {PAGE}, {SCALES_PER_KEY}] and "
            f"[requests, capacity, {SCALES_PER_KEY}]"
        )
    if sample_keys.dtype != key_cache.dtype or (
        key_scales is not None and sample_scales.dtype != key_scales.dtype
    ):
        raise ValueError("Samples must have the dtypes of the keys and their scales")
    if key_cache.dtype not in FORMATS:
        raise ValueError("Keys must be BF16, FP8 (float8_e4m3fn) or NVFP4 (uint8)")
    if (key_cache.dtype == torch.uint8) != (key_scales is not None):
        raise ValueError("NVFP4 keys need scales, BF16 and FP8 ones none")
    if (
        key_cache.shape[1:] != (PAGE, width)
        or sample_ends.shape[0] != requests
        or offsets.shape[0] < capacity
        or block_table.shape[0] < requests
        or samples_per_run < 1
    ):
        raise ValueError("Mismatched sample rows, keys, sample ends, offsets or table")
    args = (key_cache, key_scales, block_table, offsets, sample_ends, sample_keys)
    if requests and capacity:
        launch(
            indexer_sm100.key_sample_kernel,
            (requests, capacity // TILE),
            TILE,
            (*args, sample_scales),
            (samples_per_run, PAGE * pages_per_run, width),
            module="sdsa_indexer",
            key_files=(indexer_sm100.__file__,),
        )


@flashinfer_api(trace=thresholds_from_sample_trace)
def thresholds_from_sample(
    sample_scores: torch.Tensor,
    sample_top: torch.Tensor,
    *,
    thresholds: torch.Tensor,
    counters: torch.Tensor,
) -> None:
    """Set each query row's threshold for
    :func:`indexer_threshold_select` from a sample of its scores,
    and zero its counters. It runs as one launch without host synchronization,
    so it can be captured in a CUDA graph.

    Parameters
    ----------
    sample_scores : torch.Tensor
        float32 ``[rows, samples]``: each row's sampled scores.
    sample_top : torch.Tensor
        int32 ``[rows, rank]``: each row's Top positions among its samples.
    thresholds : torch.Tensor
        float32 ``[rows]``, output: the least of the row's sampled Top scores. A
        -1 position or a NaN score counts as -inf, since dummy and capture passes
        can feed NaN from uninitialized memory.
    counters : torch.Tensor
        int32 ``[rows, 2]``, output: zeroed.
    """
    if not is_cute_dsl_experimental_available():
        raise RuntimeError("thresholds_from_sample needs CuTe DSL 4.7 or newer")
    from ..cute_dsl.launch import launch
    from . import indexer_sm100
    from .indexer_sm100 import COUNTERS, THRESHOLD_ROWS_PER_CTA

    rows, rank = sample_top.shape
    if {sample_scores.shape[0], thresholds.shape[0], counters.shape[0]} != {rows}:
        raise ValueError("Mismatched sample rows, thresholds or counters")
    if counters.shape[1:] != (COUNTERS,):
        raise ValueError(f"counters must be [rows, {COUNTERS}]")
    if rows:
        launch(
            indexer_sm100.thresholds_kernel,
            (-(-rows // THRESHOLD_ROWS_PER_CTA), 1),
            32 * THRESHOLD_ROWS_PER_CTA,
            (sample_scores, sample_top, thresholds, counters),
            (rank,),
            module="sdsa_indexer",
            key_files=(indexer_sm100.__file__,),
        )
