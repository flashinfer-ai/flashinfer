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

Host side of the Cake FP8 MLA paged decode on Rubin (SM107).

The decode reads the E4M3 query ``[batch, q_len, num_heads, latent + 64]``
and the E4M3 paged latent cache ``[num_pages, page_size, latent + 64]`` in
place (the latent and rope halves are strided views of the caller's
tensors, no copy), scores every query token against its request's keys
(token ``s`` of ``q_len`` sees the first ``seq_len - (q_len - 1) + s``
keys), runs the softmax in FP16 and writes the normalized output, E4M3 or
BF16, and the base-2 log-sum-exp of the scaled logits.

Work is a host plan: each 2-CTA cluster takes a list of segments, each a
run of one work item's 128-key tiles.  An item holds ``128 // num_heads``
consecutive query tokens of one request (all its heads); an item cut over
several clusters is merged inside the kernel through the part buffers of
the workspace.  :func:`plan` picks, of a few ways to cut the items, the one
of least estimated cost per cluster (the cost model of the kernel's own
tests); a request's token groups run on adjacent clusters so that they read
each page close together.  The plan depends on the KV lengths, the query
tokens, the heads, the latent width and the device's cluster count.

A call of at least :data:`DEAL_ITEMS_PER_CLUSTER` items per cluster whose
build has a dealt program (BF16 output, 32- or 64-key pages, latent 512)
runs that program (:func:`dealt_record`, host-known values only).  Its plan
is every item whole, in request order, in one list: each cluster takes its
next item from a ticket counter in the workspace's first flag word, so the
items fall to the clusters as they free up and the work balances on the
device lengths.  The launch leaves the counter zero.

Two host paths:

- :func:`rubin_mla_fp8_paged_decode` (the ``backend="cake"`` route of
  :func:`flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla` on SM107)
  plans every request at :func:`uniform_bound` of ``max_seq_len``, a
  host-known bound, so the plan reads no device value.  The kernel reads each
  request's length from ``seq_lens`` and stops every part at the request's
  last 128-key tile: a part planned past the length loads nothing and writes
  an empty partial.  The plan's two int32 tensors are uploaded once per key
  (device, batch, q_len, heads, latent, clusters, dealt, each token group's
  tiles at the bound) and kept: a call of a key already seen allocates
  nothing and synchronizes nothing, and a CUDA graph can capture it.  The
  first call of a key must run outside graph capture.  It serves the ``grouped`` programs; the page-128 program
  takes no part past a request's last key, so it plans actual lengths only.
  :func:`route_buffers` holds the route's SM107 checks of the public call's
  arguments and its default ``out`` and ``lse``.
- :class:`CakeRubinMlaFp8Decode` (:func:`prepare_rubin_mla_fp8_paged_decode`)
  plans once at construction, optionally from the caller's host copy of the
  KV lengths (``seq_lens_host``, required for the page-128 program), and
  holds its plan tensors; ``launch`` allocates and synchronizes nothing.

The workspace is the caller's byte buffer.  Its first bytes hold the part
flags of split items: the kernel waits on them and leaves them zero, so the
buffer must be zero on first use and its flag bytes left alone between
calls (the contract of FlashInfer's MLA workspace).  Never run two calls
concurrently on one workspace.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch

from . import cake_jit

ROPE = 64
TILE = 128  # keys per tile; a plan segment is a run of one item's tiles
ROWS = 128  # rows of a work item: its tokens' heads
PART_MAX = 16  # the most parts one item is cut into
PART_WORDS = 16384  # FP32 words of one part's output per CTA
CLUSTER = cake_jit.CLUSTER
PLAN_FIELDS = 8
# The plan's cost of a cluster, in tiles: its tiles, SEG_COST per segment and,
# with a split item, MERGE_COST[latent] + MERGE_PART_COST per part of its
# largest split item.
SEG_COST = 5
MERGE_PART_COST = 0.4
MERGE_COST = {512: 5.0, 256: 10.0}
MAX_PARTS = PART_MAX - 1
# Part slots of one plan at most: a cluster holds at most two split segments
# (its first and its last), so a device of up to 512 clusters fits.  The flag
# region is sized for this bound whatever the plan, so its bytes never overlap
# another plan's part buffers.
MAX_SLOTS = 1024
ALIGN = 256
LOG2E = 1.4426950408889634
HEAD_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128)
# A call of at least this many work items per cluster runs a dealt program
# when one is shipped for its build: its clusters take whole items from a
# ticket counter in the workspace, so the hardware's order balances them on
# the device lengths (below it, the plan's splits balance better).
DEAL_ITEMS_PER_CLUSTER = 12


# --------------------------------------------------------------------- the plan


def items(kv_lens: Sequence[int], seq_q: int, heads: int) -> list[tuple[int, int, int]]:
    """The work items, request-major: ``(request, token group, tiles)``.  A
    group holds ``128 // heads`` tokens; its tiles cover the keys its last
    token sees."""
    per = ROWS // heads
    out = []
    for b, n in enumerate(kv_lens):
        for g in range(-(-seq_q // per)):
            last = min(seq_q, (g + 1) * per) - 1
            out.append((b, g, -(-(n - (seq_q - 1) + last) // TILE)))
    return out


@dataclass(frozen=True)
class Plan:
    """One host plan: the per-cluster segment index (``clusters + 1``
    entries; a dealt plan's is ``(0, segments)``, one list every cluster takes
    from), the segment rows (``PLAN_FIELDS`` int32 each: request, token
    group, first tile, tiles, the item's parts, part, part slot, 0), the
    clusters it uses and the part slots of its split items."""

    index: tuple[int, ...]
    segments: tuple[int, ...]
    clusters: int
    slots: int


def _segments(
    owner: list[list[tuple[int, int, int]]], work: list[tuple[int, int, int]]
) -> Plan:
    cuts: dict[int, list[tuple[int, int]]] = {}
    for c, segs in enumerate(owner):
        for w, lo, _ in segs:
            cuts.setdefault(w, []).append((lo, c))
    slot_of: dict[tuple[int, int], tuple[int, int, int]] = {}
    slots = 0
    for w in sorted(cuts):
        if len(cuts[w]) > 1:
            for part, (lo, _) in enumerate(sorted(cuts[w])):
                slot_of[(w, lo)] = (slots + part, part, len(cuts[w]))
            slots += len(cuts[w])
    rows: list[int] = []
    index = [0]
    for segs in owner:
        for w, lo, n in segs:
            slot, part, nparts = slot_of.get((w, lo), (0, 0, 1))
            rows.extend([work[w][0], work[w][1], lo, n, nparts, part, slot, 0])
        index.append(len(rows) // PLAN_FIELDS)
    return Plan(tuple(index), tuple(rows or [0] * PLAN_FIELDS), len(owner), slots)


def plan_cost(p: Plan, merge_cost: float = MERGE_COST[512]) -> float:
    """The plan's estimate: its most expensive cluster."""
    worst = 0.0
    for c in range(p.clusters):
        segs = [
            p.segments[i * PLAN_FIELDS : (i + 1) * PLAN_FIELDS]
            for i in range(p.index[c], p.index[c + 1])
        ]
        split = max((r[4] for r in segs if r[4] > 1), default=0)
        cost = sum(r[3] + SEG_COST for r in segs) + (
            merge_cost + MERGE_PART_COST * split if split else 0
        )
        worst = max(worst, cost)
    return worst


def _plan(
    kv_lens: Sequence[int],
    clusters: int,
    *,
    seq_q: int = 1,
    heads: int = 128,
    max_parts: int = MAX_PARTS,
    mode: str = "auto",
    merge_cost: float = MERGE_COST[512],
) -> Plan:
    if mode == "deal":
        work = items(kv_lens, seq_q, heads)
        dealt = _segments([[(w, 0, work[w][2]) for w in range(len(work))]], work)
        return Plan(dealt.index, dealt.segments, clusters, 0)
    n_work = len(items(kv_lens, seq_q, heads))
    if mode == "auto" and len(kv_lens) < n_work <= len(kv_lens) * clusters:
        return _lockstep(
            kv_lens, clusters, seq_q=seq_q, heads=heads, merge_cost=merge_cost
        )
    if mode == "auto":
        candidates = [
            _plan(
                kv_lens,
                clusters,
                seq_q=seq_q,
                heads=heads,
                max_parts=min(parts, max_parts),
                mode=m,
            )
            for m in ("aligned", "contig", "rounds")
            for parts in (4, 8, max_parts, 1)
        ]
        return min(candidates, key=lambda p: plan_cost(p, merge_cost))
    work = items(kv_lens, seq_q, heads)
    tiles = [w[2] for w in work]
    n_items = len(tiles)
    owner: list[list[tuple[int, int, int]]] = []
    if mode == "rounds":
        full = n_items // clusters * clusters
        owner = [[] for _ in range(clusters)]
        for w in range(full):
            owner[w % clusters].append((w, 0, tiles[w]))
        rest = list(range(full, n_items))
        if rest:
            n = max(1, min(max_parts, clusters // len(rest)))
            free = sorted(range(len(owner)), key=lambda c: sum(x[2] for x in owner[c]))
            k = 0
            for w in rest:
                parts = min(n, tiles[w])
                for p in range(parts):
                    lo, hi = tiles[w] * p // parts, tiles[w] * (p + 1) // parts
                    owner[free[k % len(free)]].append((w, lo, hi - lo))
                    k += 1
    elif mode == "aligned":
        per = max(1, clusters // n_items)
        n_of = [max(1, min(per, max_parts, tiles[w])) for w in range(n_items)]
        if sum(n_of) > clusters:
            return _plan(
                kv_lens,
                clusters,
                seq_q=seq_q,
                heads=heads,
                max_parts=max_parts,
                mode="rounds",
            )
        for w in range(n_items):
            for p in range(n_of[w]):
                lo, hi = tiles[w] * p // n_of[w], tiles[w] * (p + 1) // n_of[w]
                owner.append([(w, lo, hi - lo)])
    else:
        total = sum(tiles)
        chunk = max(-(-total // clusters), -(-max(tiles) // max_parts), 1)
        starts = [0]
        for n in tiles:
            starts.append(starts[-1] + n)
        for c in range(-(-total // chunk)):
            lo, hi = c * chunk, min((c + 1) * chunk, total)
            owner.append(
                [
                    (
                        w,
                        max(lo, starts[w]) - starts[w],
                        min(hi, starts[w + 1]) - max(lo, starts[w]),
                    )
                    for w in range(n_items)
                    if max(lo, starts[w]) < min(hi, starts[w + 1])
                ]
            )
    owner = [segs for segs in owner if segs]
    return _segments(owner, work)


def _lockstep(
    kv_lens: Sequence[int],
    clusters: int,
    *,
    seq_q: int,
    heads: int,
    merge_cost: float = MERGE_COST[512],
) -> Plan:
    """A request's G token groups read the same keys: the requests are planned
    as one item each over ``clusters // G`` clusters, and each planned
    cluster's segments go to G consecutive clusters, one per group, clipped to
    that group's tiles, so the G clusters read the same pages close together."""
    work = items(kv_lens, seq_q, heads)
    groups = len(work) // len(kv_lens)
    base = _plan(kv_lens, clusters // groups, merge_cost=merge_cost)
    rows = [
        base.segments[i : i + PLAN_FIELDS]
        for i in range(0, len(base.segments), PLAN_FIELDS)
    ]
    owner = []
    for v in range(len(base.index) - 1):
        for g in range(groups):
            segs = []
            for r in rows[base.index[v] : base.index[v + 1]]:
                w = r[0] * groups + g
                n = min(r[2] + r[3], work[w][2]) - r[2]
                if n > 0:
                    segs.append((w, r[2], n))
            owner.append(segs)
    return _segments([segs for segs in owner if segs], work)


@functools.lru_cache(maxsize=4096)
def plan(
    kv_lens: tuple[int, ...],
    clusters: int,
    *,
    seq_q: int,
    heads: int,
    latent: int,
    deal: bool = False,
) -> Plan:
    """The host plan of a call (module docstring) on ``clusters`` clusters;
    ``deal``: a dealt program's plan, every item whole in request order."""
    if not 1 <= clusters <= MAX_SLOTS // 2:
        raise ValueError(
            f"the plan needs 1 to {MAX_SLOTS // 2} clusters, got {clusters}"
        )
    if not kv_lens or min(kv_lens) < seq_q:
        raise ValueError(
            "every planned request needs at least q_len keys, got "
            f"{min(kv_lens) if kv_lens else None} for q_len {seq_q}"
        )
    p = _plan(
        kv_lens,
        clusters,
        seq_q=seq_q,
        heads=heads,
        mode="deal" if deal else "auto",
        merge_cost=MERGE_COST[latent],
    )
    if p.slots > MAX_SLOTS:
        raise ValueError(f"the plan takes {p.slots} part slots, more than {MAX_SLOTS}")
    return p


def _serves(p: Plan, exact: Plan, tiles: Sequence[int], merge_cost: float) -> bool:
    """Whether ``p``, made at a longer bound, serves requests whose token
    groups hold ``tiles`` as fast as their own plan ``exact``: none of its
    parts starts past those tiles (an empty part still runs and merges), it
    takes no more part slots, and cut at those tiles it costs no more
    (:func:`plan_cost`)."""
    rows = [
        p.segments[i : i + PLAN_FIELDS] for i in range(0, len(p.segments), PLAN_FIELDS)
    ]
    if p.slots > exact.slots or any(r[2] >= tiles[r[1]] for r in rows):
        return False
    worst = 0.0
    for c in range(p.clusters):
        segs = rows[p.index[c] : p.index[c + 1]]
        split = max((r[4] for r in segs if r[4] > 1), default=0)
        cost = sum(min(r[3], tiles[r[1]] - r[2]) + SEG_COST for r in segs) + (
            merge_cost + MERGE_PART_COST * split if split else 0
        )
        worst = max(worst, cost)
    return worst <= plan_cost(exact, merge_cost)


@functools.lru_cache(maxsize=4096)
def _bound(
    n: int, batch: int, clusters: int, seq_q: int, heads: int, latent: int, deal: bool
) -> int:
    top = max(TILE, 1 << (n - 1).bit_length())
    tiles = [w[2] for w in items((n,), seq_q, heads)]
    if deal or batch * len(tiles) >= DEAL_ITEMS_PER_CLUSTER * clusters:
        return top
    exact = plan((n,) * batch, clusters, seq_q=seq_q, heads=heads, latent=latent)
    step = top
    while step >= TILE:
        bound = -(-n // step) * step
        p = plan((bound,) * batch, clusters, seq_q=seq_q, heads=heads, latent=latent)
        if _serves(p, exact, tiles, MERGE_COST[latent]):
            return bound
        step //= 2
    return n


def uniform_bound(
    max_seq_len: int,
    batch: int,
    clusters: int,
    *,
    seq_q: int,
    heads: int,
    latent: int,
    deal: bool,
) -> int:
    """The KV length the route plans every request at for ``max_seq_len``:
    its token groups' tiles cover those of ``max_seq_len``.

    The kernel stops each part at its request's length, so a plan made at a
    longer bound serves the call, and the route keeps one plan per bound.  A
    dealt plan, or any plan of at least :data:`DEAL_ITEMS_PER_CLUSTER` items
    per cluster, runs items whole, so its bound is the power of two of
    ``max_seq_len``: one plan per power of two, where a plan is largest.  A
    smaller plan cuts items over clusters, and a longer bound moves the cuts:
    the real tiles fill only its first parts.  Its bound is the coarsest
    ``ceil(max_seq_len / step) * step``, ``step`` from that power of two
    halved down to a tile, whose plan :func:`_serves` the call; else a length
    of the same tiles.  On SM107, at ``2**k + 1`` keys a request, the power
    of two alone ran up to 1.36x slower than ``max_seq_len``'s own plan on a
    smaller plan and the cost bound without the part checks 1.12x; this rule
    and the power of two of a large call ran at most 1.5% slower.  A bound
    that also keeps every cluster's cost kept about one plan per tile."""
    # One bound per tile vector: the least length that has it.
    per = ROWS // heads
    tiles = [w[2] for w in items((max_seq_len,), seq_q, heads)]
    n = max(
        seq_q,
        *(
            TILE * (t - 1) + 1 + seq_q - min(seq_q, (g + 1) * per)
            for g, t in enumerate(tiles)
        ),
    )
    return _bound(n, batch, clusters, seq_q, heads, latent, deal)


@functools.cache
def device_clusters(device_index: int) -> int:
    """The 2-CTA clusters device ``device_index`` holds at once at one CTA per
    SM (the decode takes the oversized shared memory of an SM): CUTLASS's
    occupancy probe when it is installed, else half the SM count."""
    sm = cake_jit.sm_count(device_index)
    try:
        from ...attention.prims_ts.common.hardware import get_max_active_clusters

        with torch.cuda.device(device_index):
            clusters = int(get_max_active_clusters(CLUSTER))
    except Exception:  # noqa: BLE001  (no occupancy probe installed)
        return max(1, sm // CLUSTER)
    if clusters < 1 or clusters * CLUSTER > sm:
        return max(1, sm // CLUSTER)
    return clusters


# --------------------------------------------------------------------- the workspace


def _round_up(n: int, m: int) -> int:
    return -(-n // m) * m


@dataclass(frozen=True)
class Region:
    """One workspace region: byte offset, bytes, dtype and element count."""

    name: str
    offset: int
    nbytes: int
    dtype: torch.dtype
    numel: int


def workspace_layout(slots: int, rows: int) -> tuple[Region, ...]:
    """The regions a plan of ``slots`` part slots and a call of ``rows``
    output rows carve from the workspace: the part flags first, at a size
    fixed for :data:`MAX_SLOTS` (the bytes the kernel leaves zero), then the
    parts' LSE and output, an LSE scratch for a call that asks for no LSE and
    four words for the page-128 program's unused dump operands."""
    n = max(slots, 1)
    spec = (
        ("part_flag", MAX_SLOTS * PART_MAX * CLUSTER, torch.uint32),
        ("part_lse", n * CLUSTER * ROWS, torch.float32),
        ("part_o", n * CLUSTER * PART_WORDS, torch.float32),
        ("lse_scratch", max(rows, 1), torch.float32),
        ("p_dump", 4, torch.uint32),
        ("stats_dump", 4, torch.float32),
    )
    regions = []
    offset = 0
    for name, numel, dtype in spec:
        nbytes = numel * 4
        regions.append(Region(name, offset, nbytes, dtype, numel))
        offset = _round_up(offset + nbytes, ALIGN)
    return tuple(regions)


def workspace_bytes(slots: int, rows: int) -> int:
    """Bytes of workspace a call needs (:func:`workspace_layout`)."""
    last = workspace_layout(slots, rows)[-1]
    return last.offset + last.nbytes


def _carve(workspace: torch.Tensor, slots: int, rows: int) -> dict[str, torch.Tensor]:
    if workspace.device.type != "cuda" or workspace.dtype not in (
        torch.uint8,
        torch.int8,
    ):
        raise ValueError(
            "workspace_buffer must be a CUDA uint8 or int8 tensor, got "
            f"{workspace.dtype} on {workspace.device}"
        )
    if not workspace.is_contiguous() or workspace.data_ptr() % ALIGN:
        raise ValueError(
            f"workspace_buffer must be contiguous and {ALIGN}-byte aligned"
        )
    need = workspace_bytes(slots, rows)
    flat = workspace.view(torch.uint8).view(-1)
    if flat.numel() < need:
        raise ValueError(
            f"workspace_buffer holds {flat.numel()} bytes; this call needs {need}"
        )
    return {
        r.name: flat[r.offset : r.offset + r.nbytes].view(r.dtype)
        for r in workspace_layout(slots, rows)
    }


# --------------------------------------------------------------------- the call


@dataclass(frozen=True)
class Problem:
    """What a call's tensors say: the program, the shape scalars and the views
    the program reads."""

    record: str
    batch: int
    q_len: int
    heads: int
    latent: int
    page_size: int
    rows: int
    q_latent: torch.Tensor
    q_rope: torch.Tensor
    c_latent: torch.Tensor
    c_rope: torch.Tensor


def program_for(
    out_dtype: torch.dtype, page_size: int, latent: int, heads: int, q_len: int
) -> tuple[Optional[str], Optional[str]]:
    """``(record, None)`` of the program that serves a call, or ``(None,
    reason)``."""
    arch = cake_jit.ARCHES[0]
    out = {torch.float8_e4m3fn: "e4m3", torch.bfloat16: "bf16"}.get(out_dtype)
    if out is None:
        return None, f"out must be bfloat16 or float8_e4m3fn, got {out_dtype}"
    if heads not in HEAD_COUNTS:
        return None, f"num_heads must be a power of two up to 128, got {heads}"
    if page_size == 128:
        if latent == 512 and heads == 128 and q_len == 1 and out == "e4m3":
            return cake_jit.record_for("page128", arch, dumps=False), None
        return None, (
            "page_size 128 is served for 128 heads, one query token, "
            "kv_lora_rank 512 and float8_e4m3fn output only"
        )
    record = cake_jit.record_for(
        "grouped", arch, out=out, page=page_size, latent=latent, deal=None
    )
    if record is None:
        return None, (
            f"no program for kv_lora_rank {latent}, page_size {page_size} and "
            f"{out_dtype} output (served: kv_lora_rank 512 at page_size 32 / 64 "
            "with bfloat16 or float8_e4m3fn output, kv_lora_rank 256 at "
            "page_size 64 with bfloat16 output)"
        )
    return record, None


def dealt_record(record: str, batch: int, q_len: int, heads: int, clusters: int) -> str:
    """The dealt program of ``record``'s build when one is shipped and the call
    holds at least :data:`DEAL_ITEMS_PER_CLUSTER` work items per cluster (a
    request's ``ceil(q_len / (128 // heads))`` token groups each), else
    ``record``: host-known values only."""
    entry = cake_jit.MODULES[record]
    if entry["variant"] != "grouped":
        return record
    groups = -(-q_len // (ROWS // heads))
    if batch * groups < DEAL_ITEMS_PER_CLUSTER * clusters:
        return record
    build = {k: v for k, v in entry["build"].items() if k != "deal"}
    dealt = cake_jit.record_for("grouped", cake_jit.ARCHES[0], deal=True, **build)
    return record if dealt is None else dealt


def _deals(record: str) -> bool:
    return bool(cake_jit.MODULES[record]["build"].get("deal", False))


def _problem(query: torch.Tensor, kv_cache: torch.Tensor, out: torch.Tensor) -> Problem:
    e4m3 = torch.float8_e4m3fn
    if query.dtype != e4m3 or kv_cache.dtype != e4m3:
        raise ValueError(
            "the Rubin Cake FP8 MLA decode takes float8_e4m3fn query and kv_cache, "
            f"got {query.dtype} and {kv_cache.dtype}"
        )
    if query.dim() != 4:
        raise ValueError(
            "query must be [batch, q_len, num_heads, kv_lora_rank + 64], got "
            f"{tuple(query.shape)}"
        )
    if kv_cache.dim() == 4:
        if kv_cache.shape[1] != 1:
            raise ValueError(
                "a 4-D kv_cache must be [num_pages, 1, page_size, dim], got "
                f"{tuple(kv_cache.shape)}"
            )
        kv_cache = kv_cache.squeeze(1)
    if kv_cache.dim() != 3:
        raise ValueError(
            f"kv_cache must be [num_pages, page_size, dim], got {tuple(kv_cache.shape)}"
        )
    batch, q_len, heads, dim = (int(x) for x in query.shape)
    latent = dim - ROPE
    if latent not in (512, 256) or int(kv_cache.shape[-1]) != dim:
        raise ValueError(
            "query and kv_cache rows must be kv_lora_rank + 64 wide with "
            f"kv_lora_rank 512 or 256, got {dim} and {int(kv_cache.shape[-1])}"
        )
    page_size = int(kv_cache.shape[1])
    record, reason = program_for(out.dtype, page_size, latent, heads, q_len)
    if record is None:
        raise ValueError(f"the Rubin Cake FP8 MLA decode: {reason}")
    if tuple(out.shape) != (batch, q_len, heads, latent):
        raise ValueError(
            f"out must be {(batch, q_len, heads, latent)}, got {tuple(out.shape)}"
        )
    if query.stride(-1) != 1 or kv_cache.stride(-1) != 1:
        raise ValueError("query and kv_cache need a unit stride along their last dim")
    variant = cake_jit.MODULES[record]["variant"]
    try:
        # The grouped program reads Q as rows [1, batch * q_len * heads]; the
        # page-128 program as [batch, heads] (one token).  Both are views.
        q3 = (
            query.view(1, batch * q_len * heads, dim)
            if variant == "grouped"
            else query.view(batch, heads, dim)
        )
    except RuntimeError:
        raise ValueError(
            "query's batch, q_len and heads dims must be dense over its rows "
            "(a view that flattens them must exist)"
        ) from None
    u8 = torch.uint8
    return Problem(
        record=record,
        batch=batch,
        q_len=q_len,
        heads=heads,
        latent=latent,
        page_size=page_size,
        rows=batch * q_len * heads,
        q_latent=q3[..., :latent].view(u8),
        q_rope=q3[..., latent:].view(u8),
        c_latent=kv_cache[..., :latent].view(u8),
        c_rope=kv_cache[..., latent:].view(u8),
    )


def _check_index(name: str, t: torch.Tensor, batch: int, ndim: int) -> None:
    if t.dtype != torch.int32 or t.dim() != ndim or int(t.shape[0]) != batch:
        raise ValueError(
            f"{name} must be int32 with {ndim} dims and {batch} rows, got "
            f"{t.dtype} {tuple(t.shape)}"
        )


def _values(
    p: Problem,
    *,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    lse: Optional[torch.Tensor],
    regions: dict[str, torch.Tensor],
    plan_index: torch.Tensor,
    plan_segments: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
) -> dict[str, Any]:
    """The logical argument values of the program's ``run``."""
    return {
        "q_latent": p.q_latent,
        "q_rope": p.q_rope,
        "c_latent": p.c_latent,
        "c_rope": p.c_rope,
        "page_table": block_tables,
        "seq_lens": seq_lens,
        "out": out.view(torch.uint8),
        "lse": regions["lse_scratch"][: p.rows] if lse is None else lse.view(-1),
        "p_dump": regions["p_dump"],
        "stats_dump": regions["stats_dump"],
        "part_o": regions["part_o"],
        "part_lse": regions["part_lse"],
        "part_flag": regions["part_flag"],
        "plan_index": plan_index,
        "plan": plan_segments,
        "batch": p.batch,
        "seq_q": p.q_len,
        "heads_log2": p.heads.bit_length() - 1,
        "page_count": int(block_tables.shape[1]),
        "softmax_scale_log2": float(bmm1_scale) * LOG2E,
        "skip_corr_threshold": 0.0,
        "output_scale": float(bmm2_scale),
    }


def _checked_scales(bmm1_scale: Any, bmm2_scale: Any) -> tuple[float, float]:
    if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
        raise ValueError(
            "the Rubin Cake FP8 MLA decode takes host float bmm1_scale / bmm2_scale"
        )
    s1, s2 = float(bmm1_scale), float(bmm2_scale)
    if not (math.isfinite(s1) and s1 > 0 and math.isfinite(s2)):
        raise ValueError(
            f"bmm1_scale must be finite and positive and bmm2_scale finite, got {s1}, {s2}"
        )
    return s1, s2


def _check_lse(lse: Optional[torch.Tensor], p: Problem, device: torch.device) -> None:
    if lse is None:
        return
    if (
        lse.dtype != torch.float32
        or lse.device != device
        or tuple(lse.shape)
        not in ((p.batch, p.q_len, p.heads), (p.batch * p.q_len, p.heads))
        or not lse.is_contiguous()
    ):
        raise ValueError(
            "lse must be a contiguous float32 [batch, q_len, num_heads] or "
            "[batch * q_len, num_heads] tensor on "
            f"the query's device, got {lse.dtype} {tuple(lse.shape)}"
        )


# The plan tensors of the route's uniform plans, one per key.  Never evicted:
# a captured CUDA graph keeps reading its plan tensors.  uniform_bound bounds
# the keys of a shape: a dealt shape, or one of DEAL_ITEMS_PER_CLUSTER items
# per cluster, keeps one per power of two (11 from 128 to 131072 keys); a
# smaller shape, of entries under 48 KiB, keeps one per bound it picks (about
# 200 to 430 up to 131072 keys, at most about 12 MiB).  An entry is 4 bytes
# a cluster plus 32 a segment: 512 KiB at the largest served shape (1024
# requests of 16 tokens at 128 heads).
_UNIFORM_PLANS: dict[tuple[int, ...], tuple[Plan, torch.Tensor, torch.Tensor]] = {}


def _uniform_plan(
    device_index: int,
    batch: int,
    q_len: int,
    heads: int,
    latent: int,
    max_seq_len: int,
    deal: bool,
) -> tuple[Plan, torch.Tensor, torch.Tensor]:
    clusters = device_clusters(device_index)
    bound = uniform_bound(
        max_seq_len, batch, clusters, seq_q=q_len, heads=heads, latent=latent, deal=deal
    )
    # A plan made at the bound gives each token group the tiles of its last
    # token there; the key holds them all (last: q_len and heads fix their
    # count), so a cached plan covers every call it serves.
    tiles = tuple(w[2] for w in items((bound,), q_len, heads))
    key = (device_index, batch, q_len, heads, latent, clusters, int(deal), *tiles)
    kept = _UNIFORM_PLANS.get(key)
    if kept is not None:
        return kept
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the Rubin Cake FP8 MLA decode uploads a new bucket's plan on its first "
            "call; run one call of this bucket before capturing a CUDA graph"
        )
    p = plan(
        (bound,) * batch,
        clusters,
        seq_q=q_len,
        heads=heads,
        latent=latent,
        deal=deal,
    )
    device = torch.device("cuda", device_index)
    kept = (
        p,
        torch.tensor(p.index, dtype=torch.int32, device=device),
        torch.tensor(p.segments, dtype=torch.int32, device=device),
    )
    _UNIFORM_PLANS[key] = kept
    return kept


def rubin_mla_fp8_paged_decode(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    bmm1_scale: float,
    bmm2_scale: float,
    lse: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One decode call into the caller's ``out`` (and base-2 ``lse`` when
    given) on the current stream; the plan covers ``max_seq_len`` keys per
    request, which must bound every ``seq_lens`` entry (module docstring)."""
    if query.device.type != "cuda":
        raise ValueError("query must be a CUDA tensor")
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    cake_jit.device_arch(device_index)  # raises off an exported target
    p = _problem(query, kv_cache, out)
    _check_index("block_tables", block_tables, p.batch, 2)
    _check_index("seq_lens", seq_lens, p.batch, 1)
    _check_lse(lse, p, query.device)
    s1, s2 = _checked_scales(bmm1_scale, bmm2_scale)
    max_seq_len = int(max_seq_len)
    if max_seq_len < p.q_len:
        raise ValueError(
            f"max_seq_len ({max_seq_len}) must be at least q_len ({p.q_len})"
        )
    if int(block_tables.shape[1]) * p.page_size < max_seq_len:
        raise ValueError(
            f"block_tables holds {int(block_tables.shape[1])} pages of "
            f"{p.page_size} keys, fewer than max_seq_len {max_seq_len}"
        )
    if cake_jit.MODULES[p.record]["variant"] == "page128":
        raise ValueError(
            "the Rubin Cake FP8 MLA decode plans page_size 128 from the actual KV "
            "lengths: call prepare_rubin_mla_fp8_paged_decode(..., seq_lens_host=...)"
        )
    p = replace(
        p,
        record=dealt_record(
            p.record, p.batch, p.q_len, p.heads, device_clusters(device_index)
        ),
    )
    pl, plan_index, plan_segments = _uniform_plan(
        device_index,
        p.batch,
        p.q_len,
        p.heads,
        p.latent,
        max_seq_len,
        _deals(p.record),
    )
    regions = _carve(workspace_buffer, pl.slots, p.rows)
    values = _values(
        p,
        block_tables=block_tables,
        seq_lens=seq_lens,
        out=out,
        lse=lse,
        regions=regions,
        plan_index=plan_index,
        plan_segments=plan_segments,
        bmm1_scale=s1,
        bmm2_scale=s2,
    )
    record = cake_jit.MODULES[p.record]
    cake_jit.run_module(
        p.record,
        values,
        grid=cake_jit.launch_grid(record, clusters=pl.clusters),
        device_index=device_index,
    )
    return out


class CakeRubinMlaFp8Decode:
    """Prepared launcher: validation, the host plan, the plan upload and the
    workspace carve at construction; ``launch`` allocates, synchronizes and
    reads nothing.  ``seq_lens_host`` (a host copy of ``seq_lens``) plans the
    actual lengths; without it every request is planned at ``max_seq_len``
    (each part stops at its request's length in the kernel).  The page-128 program plans
    the actual lengths only, so it needs ``seq_lens_host``.
    The runner holds its plan tensors; keep it alive while a graph that
    captured its launch replays."""

    def __init__(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int,
        out: torch.Tensor,
        workspace_buffer: torch.Tensor,
        *,
        bmm1_scale: float,
        bmm2_scale: float,
        lse: Optional[torch.Tensor] = None,
        seq_lens_host: Optional[Sequence[int]] = None,
        clusters: Optional[int] = None,
    ) -> None:
        if query.device.type != "cuda":
            raise ValueError("query must be a CUDA tensor")
        device_index = query.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        self.device_index = device_index
        self.arch = cake_jit.device_arch(device_index)
        p = _problem(query, kv_cache, out)
        _check_index("block_tables", block_tables, p.batch, 2)
        _check_index("seq_lens", seq_lens, p.batch, 1)
        _check_lse(lse, p, query.device)
        s1, s2 = _checked_scales(bmm1_scale, bmm2_scale)
        if seq_lens_host is None and cake_jit.MODULES[p.record]["variant"] == "page128":
            raise ValueError(
                "the page_size 128 program plans the actual KV lengths: pass "
                "seq_lens_host"
            )
        lens = (
            tuple(int(n) for n in seq_lens_host)
            if seq_lens_host is not None
            else (int(max_seq_len),) * p.batch
        )
        if len(lens) != p.batch:
            raise ValueError(
                f"seq_lens_host holds {len(lens)} lengths for a batch of {p.batch}"
            )
        if max(lens) > int(block_tables.shape[1]) * p.page_size:
            raise ValueError(
                f"block_tables holds {int(block_tables.shape[1])} pages of "
                f"{p.page_size} keys, fewer than {max(lens)}"
            )
        self.clusters = (
            int(clusters) if clusters is not None else device_clusters(device_index)
        )
        p = replace(
            p, record=dealt_record(p.record, p.batch, p.q_len, p.heads, self.clusters)
        )
        self.plan = plan(
            lens,
            self.clusters,
            seq_q=p.q_len,
            heads=p.heads,
            latent=p.latent,
            deal=_deals(p.record),
        )
        device = query.device
        self.plan_index = torch.tensor(
            self.plan.index, dtype=torch.int32, device=device
        )
        self.plan_segments = torch.tensor(
            self.plan.segments, dtype=torch.int32, device=device
        )
        self.record = p.record
        self.problem = p
        self.out = out
        self.lse = lse
        regions = _carve(workspace_buffer, self.plan.slots, p.rows)
        self.values = _values(
            p,
            block_tables=block_tables,
            seq_lens=seq_lens,
            out=out,
            lse=lse,
            regions=regions,
            plan_index=self.plan_index,
            plan_segments=self.plan_segments,
            bmm1_scale=s1,
            bmm2_scale=s2,
        )
        self.grid = cake_jit.launch_grid(
            cake_jit.MODULES[p.record], clusters=self.plan.clusters
        )

    def load(self) -> None:
        """Load (or JIT-build) the program; call once before timing."""
        cake_jit.load(self.record, self.arch)

    def launch(self) -> torch.Tensor:
        """Enqueue the decode on the current stream."""
        cake_jit.run_module(
            self.record, self.values, grid=self.grid, device_index=self.device_index
        )
        return self.out

    __call__ = launch


def prepare_rubin_mla_fp8_paged_decode(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    bmm1_scale: float,
    bmm2_scale: float,
    lse: Optional[torch.Tensor] = None,
    seq_lens_host: Optional[Sequence[int]] = None,
) -> CakeRubinMlaFp8Decode:
    """A :class:`CakeRubinMlaFp8Decode` for repeated launches with fixed bindings."""
    return CakeRubinMlaFp8Decode(
        query,
        kv_cache,
        block_tables,
        seq_lens,
        max_seq_len,
        out,
        workspace_buffer,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        lse=lse,
        seq_lens_host=seq_lens_host,
    )


def route_buffers(
    *,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    seq_lens: Optional[torch.Tensor],
    sparse_mla_top_k: int,
    out: Optional[torch.Tensor],
    bmm1_scale: Any,
    bmm2_scale: Any,
    sinks: Optional[Sequence[torch.Tensor]],
    skip_softmax_threshold_scale_factor: Optional[float],
    enable_pdl: Optional[bool],
    uses_shared_paged_kv_idx: bool,
    lse: Optional[torch.Tensor],
    return_lse: bool,
    cum_seq_lens_q: Optional[torch.Tensor],
    max_q_len: Optional[int],
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor],
    sparse_mla_top_k_lens: Optional[torch.Tensor],
    enable_dcp: bool,
    use_fp16_softmax: Optional[bool],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The checks of ``backend="cake"`` of
    ``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla`` on SM107: a
    ``ValueError`` naming the arguments this decode does not take, else the
    call's ``out`` and ``lse`` (a new BF16 ``out`` when ``None``; a new
    float32 ``lse`` when ``return_lse`` and ``None``)."""
    unsupported = []
    if sparse_mla_top_k > 0 or sparse_mla_top_k_lens is not None:
        unsupported.append("sparse_mla_top_k")
    if sinks is not None:
        unsupported.append("sinks")
    if skip_softmax_threshold_scale_factor is not None:
        unsupported.append("skip_softmax_threshold_scale_factor")
    if enable_pdl:
        unsupported.append("enable_pdl")
    if cum_seq_lens_q is not None or max_q_len is not None:
        unsupported.append("cum_seq_lens_q (packed variable-length queries)")
    if multi_ctas_kv_counter_buffer is not None:
        unsupported.append("multi_ctas_kv_counter_buffer")
    if enable_dcp:
        unsupported.append("enable_dcp")
    if not uses_shared_paged_kv_idx:
        unsupported.append("uses_shared_paged_kv_idx=False")
    if unsupported:
        raise ValueError(
            "backend='cake' on SM107 does not support " + ", ".join(unsupported)
        )
    if kv_cache.dtype == torch.uint8:
        raise ValueError(
            "backend='cake' on SM107 takes an E4M3 cache here; the NVFP4 cache "
            "takes flashinfer.mla.cake_mla_nvfp4_paged_decode"
        )
    if query.dtype != torch.float8_e4m3fn or kv_cache.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "backend='cake' on SM107 requires float8_e4m3fn query and kv_cache, got "
            f"{query.dtype} and {kv_cache.dtype}"
        )
    if use_fp16_softmax is not True:
        raise ValueError(
            "backend='cake' on SM107 computes the softmax in FP16: pass "
            "use_fp16_softmax=True"
        )
    if seq_lens is None:
        raise ValueError("backend='cake' requires seq_lens")
    if qk_rope_head_dim != 64 or kv_lora_rank + qk_rope_head_dim != query.shape[-1]:
        raise ValueError(
            "backend='cake' on SM107 takes qk_rope_head_dim=64 and query rows of "
            f"kv_lora_rank + 64, got {qk_rope_head_dim}, {kv_lora_rank} and "
            f"{query.shape[-1]}"
        )
    if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
        raise ValueError("backend='cake' takes host float bmm1_scale / bmm2_scale")
    if out is None:
        out = torch.empty(
            (*query.shape[:-1], kv_lora_rank),
            dtype=torch.bfloat16,
            device=query.device,
        )
    if return_lse and lse is None:
        lse = torch.empty(query.shape[:-1], dtype=torch.float32, device=query.device)
    return out, lse


def unsupported_reason(
    query: torch.Tensor, kv_cache: torch.Tensor, out_dtype: torch.dtype
) -> Optional[str]:
    """Why no program serves a call with these tensors, or ``None``."""
    if query.dim() != 4 or kv_cache.dim() not in (3, 4):
        return "query must be 4-D and kv_cache 3-D or 4-D"
    dim = int(query.shape[-1])
    _, reason = program_for(
        out_dtype,
        int(kv_cache.shape[-2]),
        dim - ROPE,
        int(query.shape[2]),
        int(query.shape[1]),
    )
    return reason


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Whether ``device`` (the current CUDA device when ``None``) is an exported
    target of this package."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        index = torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        d = torch.device(device)
        if d.type != "cuda":
            return False
        index = d.index if d.index is not None else torch.cuda.current_device()
    return (
        cake_jit.arch_for_capability(tuple(torch.cuda.get_device_capability(index)))
        is not None
    )


__all__ = [
    "CakeRubinMlaFp8Decode",
    "Plan",
    "Region",
    "device_clusters",
    "is_supported",
    "items",
    "plan",
    "plan_cost",
    "prepare_rubin_mla_fp8_paged_decode",
    "program_for",
    "route_buffers",
    "rubin_mla_fp8_paged_decode",
    "unsupported_reason",
    "workspace_bytes",
    "workspace_layout",
]
