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
runs that program (:func:`dealt_program`, host-known values only).  Its plan
is every item whole, in request order, in one list: each cluster takes its
next item from a ticket counter in the workspace's first flag word, so the
items fall to the clusters as they free up and the work balances on the
device lengths.  The launch leaves the counter zero.

Two host paths:

- :func:`rubin_mla_fp8_paged_decode` (the ``backend="cake"`` route of
  :func:`flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla` on SM107)
  plans every request at :func:`uniform_bound` of ``max(max_seq_len,
  q_len)``, a host-known bound, so the plan reads no device value.  The kernel reads each
  request's length from ``seq_lens`` and stops every part at the request's
  last 128-key tile: a part planned past the length loads nothing and writes
  an empty partial.  The plan's two int32 tensors are uploaded once per key
  (device, batch, q_len, heads, latent, clusters, dealt, each token group's
  tiles at the bound) and kept: a call of a key already seen allocates
  nothing and synchronizes nothing, and a CUDA graph can capture it.  The
  first call of a key must run outside graph capture.  It serves the ``grouped`` programs; the page-128 program
  takes no part past a request's last key, so it plans actual lengths only.
  The route keys what its checks find by every tensor's shape, strides,
  dtype and device, and by the scales.  Under each key it keeps a launch per
  class of ``max_seq_len``, the tiles each token group holds: the program,
  the plan and the launch's constants.  A later call of both is two dict
  hits.  It checks only the data pointers' alignment and ``max_seq_len``
  against the page table, makes its views and launches.  The route keeps no
  tensor of the caller's.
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

The kernel multiplies each raw score ``q . k`` (of the E4M3 values) by
``bmm1_scale * log2(e)`` and subtracts the scaled row maximum, in one FP32
FMA.  Only then does it round to FP16 and exponentiate in FP16, so every
exponent is at most 0, and no score of E4M3 inputs overflows.  The
call refuses a ``bmm1_scale * log2(e)`` outside the normal FP16 range
(:data:`SCALE_LOG2_MIN`, :data:`SCALE_LOG2_MAX`), and a ``bmm2_scale`` past
the finite FP32 range (:data:`BMM2_SCALE_MAX`), which the kernel takes as an
FP32 value.  A split item's parts hold ``o * bmm2_scale`` in FP16, where
``|o| <= 2 * 448`` (P is E4M3; the row sum adds its FP16 values), and parts
of opposite signs can overflow where their merge would not.  So a call of
``|bmm2_scale|`` above :data:`SPLIT_OUTPUT_SCALE_MAX`, of either output
dtype, is planned with every item whole, and matches the one-part result.

Every tensor check the binding makes is made here first, before the launch
and before ``before_launch``: the devices, the dtypes, the contiguity of
``block_tables``, ``seq_lens`` and ``out``, and the 16-byte aligned addresses
and strides of the query and cache that the kernel reads by TMA.

The programs are the generated ``flashinfer.jit.cake_rubin_mla_fp8_decode``
constants (:data:`GROUPED`, :data:`DEALT`, :data:`PAGE128`).  The first call
of each program builds and loads it through FlashInfer's JIT: run it outside
graph capture.
"""

from __future__ import annotations

import functools
import math
import operator
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch
import tvm_ffi

from ...jit import cake_rubin_mla_fp8_decode as programs
from ...jit.cake_program import CakeProgram

ROPE = 64
TILE = 128  # keys per tile; a plan segment is a run of one item's tiles
ROWS = 128  # rows of a work item: its tokens' heads
PART_MAX = 16  # the most parts one item is cut into
PART_WORDS = 16384  # FP32 words of one part's output per CTA
CLUSTER = 2  # CTAs per cluster; the grid is CLUSTER CTAs per cluster of the plan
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
# The softmax scales the FP32 scores by bmm1_scale * log2(e) and centres
# them in FP32.  A masked key's score lies at least 2^29 below every live
# one, so its exponent leaves FP16's range and its weight is zero from about
# 2^-25 up.  The bounds are the normal FP16 range, the range the decode is
# tested over.
SCALE_LOG2_MIN = 2.0**-14
SCALE_LOG2_MAX = 65504.0
# A split part stores its output times bmm2_scale in FP16, and that output
# is at most 2 * 448 in magnitude: a call of a larger |bmm2_scale| plans every
# item whole (2 * 448 * 64 < 65504), whatever its output dtype, since parts of
# opposite signs can overflow where their merge would not.
SPLIT_OUTPUT_SCALE_MAX = 64.0
# The kernel takes bmm2_scale as an FP32 value: the largest finite FP32 number.
BMM2_SCALE_MAX = 3.4028234663852886e38
# out: the kernel stores 32-byte vectors at 32-bit byte offsets.
OUT_ALIGN = 32
OUT_BYTES_MAX = 1 << 31
# The query and cache are read by TMA: 16-byte aligned addresses and strides.
TMA_ALIGN = 16

# The grouped decode of (output, page size, latent), and the dealt program of
# a grouped one that has it; the page-128 decode.
GROUPED: dict[tuple[str, int, int], CakeProgram] = {
    ("e4m3", 64, 512): programs.E4M3_P64,
    ("bf16", 64, 512): programs.BF16_P64,
    ("bf16", 64, 256): programs.BF16_P64_L256,
    ("e4m3", 32, 512): programs.E4M3_P32,
    ("bf16", 32, 512): programs.BF16_P32,
}
DEALT: dict[CakeProgram, CakeProgram] = {
    programs.BF16_P64: programs.BF16_P64_DEAL,
    programs.BF16_P32: programs.BF16_P32_DEAL,
}
PAGE128 = programs.PAGE128
# The argument of each binding parameter, by its name in the values of a call.
ARGUMENTS = {
    "tmap_q_latent": "q_latent",
    "tmap_q_rope": "q_rope",
    "tmap_c_latent": "c_latent",
    "tmap_c_latent_t": "c_latent",
    "tmap_c_rope": "c_rope",
    "cache_seqs": "seq_lens",
    "o_out": "out",
    "lse_out": "lse",
}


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
    if mode == "whole":
        # Every item on one cluster: the cuts of one part each.
        candidates = [
            _plan(kv_lens, clusters, seq_q=seq_q, heads=heads, max_parts=1, mode=m)
            for m in ("aligned", "rounds")
        ]
        return min(candidates, key=lambda p: plan_cost(p, merge_cost))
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
    whole: bool = False,
) -> Plan:
    """The host plan of a call (module docstring) on ``clusters`` clusters;
    ``deal``: a dealt program's plan, every item whole in request order;
    ``whole``: every item whole on one cluster (:func:`_whole`)."""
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
        mode="deal" if deal else "whole" if whole else "auto",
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
def device_target(device_index: int) -> str:
    """The exact target the programs ship for the device (``sm_107a``); a
    device of another compute capability is refused."""
    capability = tuple(torch.cuda.get_device_capability(device_index))
    target = PAGE128.target_for(capability)
    if target is None:
        raise RuntimeError(
            f"device {device_index} (capability {capability}) is not a target of "
            f"the Cake Rubin FP8 MLA decode; its targets are {PAGE128.targets}"
        )
    return target


@functools.cache
def sm_count(device_index: int) -> int:
    """The device's SM count (fixed per process)."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.cache
def device_clusters(device_index: int) -> int:
    """The 2-CTA clusters device ``device_index`` holds at once at one CTA per
    SM (the decode takes the oversized shared memory of an SM): CUTLASS's
    occupancy probe when it is installed, else half the SM count."""
    sm = sm_count(device_index)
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


def _carve(
    workspace: torch.Tensor, slots: int, rows: int, device: torch.device
) -> dict[str, torch.Tensor]:
    if workspace.device != device or workspace.dtype not in (
        torch.uint8,
        torch.int8,
    ):
        raise ValueError(
            "workspace_buffer must be a uint8 or int8 tensor on the query's device "
            f"{device}, got {workspace.dtype} on {workspace.device}"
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

    program: CakeProgram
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
) -> tuple[Optional[CakeProgram], Optional[str]]:
    """``(program, None)`` of the program that serves a call, or ``(None,
    reason)``."""
    out = {torch.float8_e4m3fn: "e4m3", torch.bfloat16: "bf16"}.get(out_dtype)
    if out is None:
        return None, f"out must be bfloat16 or float8_e4m3fn, got {out_dtype}"
    if heads not in HEAD_COUNTS:
        return None, f"num_heads must be a power of two up to 128, got {heads}"
    if page_size == 128:
        if latent == 512 and heads == 128 and q_len == 1 and out == "e4m3":
            return PAGE128, None
        return None, (
            "page_size 128 is served for 128 heads, one query token, "
            "kv_lora_rank 512 and float8_e4m3fn output only"
        )
    program = GROUPED.get((out, page_size, latent))
    if program is None:
        return None, (
            f"no program for kv_lora_rank {latent}, page_size {page_size} and "
            f"{out_dtype} output (served: kv_lora_rank 512 at page_size 32 / 64 "
            "with bfloat16 or float8_e4m3fn output, kv_lora_rank 256 at "
            "page_size 64 with bfloat16 output)"
        )
    return program, None


def dealt_program(
    program: CakeProgram, batch: int, q_len: int, heads: int, clusters: int
) -> CakeProgram:
    """The dealt program of ``program``'s build when one is shipped and the call
    holds at least :data:`DEAL_ITEMS_PER_CLUSTER` work items per cluster (a
    request's ``ceil(q_len / (128 // heads))`` token groups each), else
    ``program``: host-known values only."""
    dealt = DEALT.get(program)
    if dealt is None:
        return program
    groups = -(-q_len // (ROWS // heads))
    if batch * groups < DEAL_ITEMS_PER_CLUSTER * clusters:
        return program
    return dealt


def _deals(program: CakeProgram) -> bool:
    return program in DEALT.values()


def _grid(clusters: int) -> tuple[int, int, int]:
    """``CLUSTER`` CTAs for each of the ``clusters`` clusters the plan uses."""
    if clusters <= 0:
        raise ValueError(f"the grid needs a positive cluster count, got {clusters}")
    return (CLUSTER * int(clusters), 1, 1)


def _arguments(
    program: CakeProgram, values: dict[str, Any], grid: tuple[int, int, int]
) -> tuple[Any, ...]:
    """The positional arguments of ``program``'s ``run``: each binding
    parameter's value (``values`` by :data:`ARGUMENTS`), then the grid."""
    named = dict(zip(("grid_x", "grid_y", "grid_z"), grid, strict=True))
    try:
        return tuple(
            named[name] if name in named else values[ARGUMENTS.get(name, name)]
            for name in program.args
        )
    except KeyError as missing:
        raise ValueError(
            f"{program.name} takes {missing}, which the call lacks"
        ) from None


@functools.cache
def _ffi_device(device_index: int) -> Any:
    """The tvm-ffi device of CUDA device ``device_index``."""
    return tvm_ffi.device(f"cuda:{device_index}")


# The binding's run of each program on each device, by (program name, device
# index): loaded at a program's first launch on a device.
_ENTRIES: dict[tuple[str, int], Any] = {}


def _launch(program: CakeProgram, args: tuple[Any, ...], device_index: int) -> None:
    """Launch ``program`` with ``args`` on the current stream of the device."""
    entry = _ENTRIES.get((program.name, device_index))
    if entry is None:
        entry = program.entry(device_target(device_index))
        _ENTRIES[(program.name, device_index)] = entry
    stream = torch._C._cuda_getCurrentRawStream(device_index)
    with tvm_ffi.use_raw_stream(_ffi_device(device_index), stream):
        entry(*args)


def _inputs(
    query: torch.Tensor, kv_cache: torch.Tensor, out_dtype: torch.dtype
) -> tuple[CakeProgram, torch.Tensor, torch.Tensor] | str:
    """``(program, q rows, 3-D cache)`` of a call with these tensors, or the
    reason no program serves it: every check of the call on the query, the
    cache and the output dtype (:func:`_problem`, :func:`unsupported_reason`)."""
    e4m3 = torch.float8_e4m3fn
    if query.dtype != e4m3 or kv_cache.dtype != e4m3:
        return (
            "the Rubin Cake FP8 MLA decode takes float8_e4m3fn query and kv_cache, "
            f"got {query.dtype} and {kv_cache.dtype}"
        )
    if query.dim() != 4:
        return (
            "query must be [batch, q_len, num_heads, kv_lora_rank + 64], got "
            f"{tuple(query.shape)}"
        )
    if kv_cache.dim() == 4:
        if kv_cache.shape[1] != 1:
            return (
                "a 4-D kv_cache must be [num_pages, 1, page_size, dim], got "
                f"{tuple(kv_cache.shape)}"
            )
        kv_cache = kv_cache.squeeze(1)
    if kv_cache.dim() != 3:
        return (
            f"kv_cache must be [num_pages, page_size, dim], got {tuple(kv_cache.shape)}"
        )
    batch, q_len, heads, dim = (int(x) for x in query.shape)
    latent = dim - ROPE
    if latent not in (512, 256) or int(kv_cache.shape[-1]) != dim:
        return (
            "query and kv_cache rows must be kv_lora_rank + 64 wide with "
            f"kv_lora_rank 512 or 256, got {dim} and {int(kv_cache.shape[-1])}"
        )
    program, reason = program_for(
        out_dtype, int(kv_cache.shape[1]), latent, heads, q_len
    )
    if program is None:
        return f"the Rubin Cake FP8 MLA decode: {reason}"
    if kv_cache.device != query.device:
        return (
            "query and kv_cache must be on one device, got "
            f"{query.device} and {kv_cache.device}"
        )
    if query.stride(-1) != 1 or kv_cache.stride(-1) != 1:
        return "query and kv_cache need a unit stride along their last dim"
    try:
        # The grouped program reads Q as rows [1, batch * q_len * heads]; the
        # page-128 program as [batch, heads] (one token).  Both are views.
        q3 = (
            query.view(1, batch * q_len * heads, dim)
            if program is not PAGE128
            else query.view(batch, heads, dim)
        )
    except RuntimeError:
        return (
            "query's batch, q_len and heads dims must be dense over its rows "
            "(a view that flattens them must exist)"
        )
    for name, t in (("query", q3), ("kv_cache", kv_cache)):
        if not _tma_ready(t):
            return (
                f"{name} must start at a {TMA_ALIGN}-byte aligned address with row "
                f"and page strides of a multiple of {TMA_ALIGN} bytes (the decode "
                f"reads it by TMA), got data_ptr() % {TMA_ALIGN} == "
                f"{t.data_ptr() % TMA_ALIGN} and strides {tuple(t.stride())}"
            )
    return program, q3, kv_cache


def _tma_ready(t: torch.Tensor) -> bool:
    """Whether the 1-byte rows of ``t`` (3-D, unit last stride) suit the
    binding's tensor maps: a 16-byte aligned address, a row stride of a
    multiple of 16 bytes, and so the stride of every longer outer dim."""
    return t.data_ptr() % TMA_ALIGN == 0 and all(
        s % TMA_ALIGN == 0
        for axis, (n, s) in enumerate(zip(t.shape[:-1], t.stride()[:-1], strict=True))
        if n > 1 or axis == t.dim() - 2
    )


def _problem(query: torch.Tensor, kv_cache: torch.Tensor, out: torch.Tensor) -> Problem:
    checked = _inputs(query, kv_cache, out.dtype)
    if isinstance(checked, str):
        raise ValueError(checked)
    program, q3, kv_cache = checked
    batch, q_len, heads, dim = (int(x) for x in query.shape)
    latent = dim - ROPE
    if tuple(out.shape) != (batch, q_len, heads, latent):
        raise ValueError(
            f"out must be {(batch, q_len, heads, latent)}, got {tuple(out.shape)}"
        )
    if out.device != query.device or not out.is_contiguous():
        raise ValueError(
            f"out must be contiguous on the query's device {query.device}, got "
            f"{'a contiguous' if out.is_contiguous() else 'a strided'} tensor on "
            f"{out.device}"
        )
    if out.data_ptr() % OUT_ALIGN:
        raise ValueError(
            f"out must start at a {OUT_ALIGN}-byte aligned address (the decode "
            f"stores {OUT_ALIGN}-byte vectors), got data_ptr() % {OUT_ALIGN} == "
            f"{out.data_ptr() % OUT_ALIGN}"
        )
    if out.numel() * out.element_size() > OUT_BYTES_MAX:
        raise ValueError(
            f"out holds {out.numel() * out.element_size()} bytes, more than the "
            "2^31 the decode's 32-bit output offsets reach: split the batch"
        )
    u8 = torch.uint8
    return Problem(
        program=program,
        batch=batch,
        q_len=q_len,
        heads=heads,
        latent=latent,
        page_size=int(kv_cache.shape[1]),
        rows=batch * q_len * heads,
        q_latent=q3[..., :latent].view(u8),
        q_rope=q3[..., latent:].view(u8),
        c_latent=kv_cache[..., :latent].view(u8),
        c_rope=kv_cache[..., latent:].view(u8),
    )


def _check_index(
    name: str, t: torch.Tensor, batch: int, ndim: int, device: torch.device
) -> None:
    if t.dtype != torch.int32 or t.dim() != ndim or int(t.shape[0]) != batch:
        raise ValueError(
            f"{name} must be int32 with {ndim} dims and {batch} rows, got "
            f"{t.dtype} {tuple(t.shape)}"
        )
    if t.device != device or not t.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous on the query's device {device}, got "
            f"{'a contiguous' if t.is_contiguous() else 'a strided'} tensor on "
            f"{t.device}"
        )


def _check_tables(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    p: Problem,
    device: torch.device,
    max_keys: int,
) -> None:
    """The checks of ``block_tables`` and ``seq_lens``: int32, contiguous, on
    the query's device, a row per request, and pages for ``max_keys`` keys.  A
    request reads its first page even at length 0 (the plan gives it at least
    ``q_len`` keys), so a table of no column is refused unless the batch is
    empty."""
    _check_index("block_tables", block_tables, p.batch, 2, device)
    _check_index("seq_lens", seq_lens, p.batch, 1, device)
    pages = int(block_tables.shape[1])
    if p.batch and pages == 0:
        raise ValueError(
            "block_tables must hold at least one page per request: the decode "
            "reads a request's first page even at length 0"
        )
    if pages * p.page_size < max_keys:
        raise ValueError(
            f"block_tables holds {pages} pages of {p.page_size} keys, fewer than "
            f"{max_keys}"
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
    """The argument values of the program's ``run``, by name (the binding
    parameters through :data:`ARGUMENTS`)."""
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
    if not SCALE_LOG2_MIN <= s1 * LOG2E <= SCALE_LOG2_MAX:
        raise ValueError(
            "bmm1_scale * log2(e) must be a normal FP16 number, in [2^-14, 65504] "
            f"(the tested range), got bmm1_scale {s1}"
        )
    if not (math.isfinite(s2) and abs(s2) <= BMM2_SCALE_MAX):
        raise ValueError(
            "bmm2_scale must be a finite FP32 number, |bmm2_scale| <= "
            f"{BMM2_SCALE_MAX} (the decode takes it as an FP32 value), got {s2}"
        )
    return s1, s2


def _whole(bmm2_scale: float) -> bool:
    """Whether the call plans every item whole: a ``|bmm2_scale|`` above
    :data:`SPLIT_OUTPUT_SCALE_MAX`, whose split parts could pass FP16's range,
    for either output dtype (module docstring)."""
    return abs(bmm2_scale) > SPLIT_OUTPUT_SCALE_MAX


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
# A miss plans and uploads under this lock, so concurrent first calls of a key
# publish one entry: a replaced entry would free plan tensors that a graph
# captured by another thread still reads.
_UNIFORM_PLANS_LOCK = threading.Lock()


def _uniform_plan(
    device_index: int,
    batch: int,
    q_len: int,
    heads: int,
    latent: int,
    max_seq_len: int,
    deal: bool,
    whole: bool = False,
) -> tuple[Plan, torch.Tensor, torch.Tensor]:
    clusters = device_clusters(device_index)
    # Items run whole in a dealt or whole plan, so their bound is the power of
    # two of max_seq_len (uniform_bound).
    bound = uniform_bound(
        max_seq_len,
        batch,
        clusters,
        seq_q=q_len,
        heads=heads,
        latent=latent,
        deal=deal or whole,
    )
    # A plan made at the bound gives each token group the tiles of its last
    # token there; the key holds them all (last: q_len and heads fix their
    # count), so a cached plan covers every call it serves.
    tiles = tuple(w[2] for w in items((bound,), q_len, heads))
    key = (
        device_index,
        batch,
        q_len,
        heads,
        latent,
        clusters,
        int(deal),
        int(whole),
        *tiles,
    )
    kept = _UNIFORM_PLANS.get(key)
    if kept is not None:
        return kept
    with _UNIFORM_PLANS_LOCK:
        kept = _UNIFORM_PLANS.get(key)
        if kept is not None:
            return kept
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the Rubin Cake FP8 MLA decode uploads a new bucket's plan on its "
                "first call; run one call of this bucket before capturing a CUDA graph"
            )
        p = plan(
            (bound,) * batch,
            clusters,
            seq_q=q_len,
            heads=heads,
            latent=latent,
            deal=deal,
            whole=whole,
        )
        device = torch.device("cuda", device_index)
        kept = (
            p,
            torch.tensor(p.index, dtype=torch.int32, device=device),
            torch.tensor(p.segments, dtype=torch.int32, device=device),
        )
        _UNIFORM_PLANS[key] = kept
    return kept


# --------------------------------------------------------------------- the route's calls

# A view of a caller tensor's bytes: its size, its strides and its storage
# offset past the caller tensor's, all in bytes.
_Geometry = tuple[tuple[int, ...], tuple[int, ...], int]
# The positions of a call's tensors in the tuple :func:`rubin_mla_fp8_paged_decode`
# builds for each launch, before its regions of the workspace (:class:`_Launch`).
_FRESH = {
    "q_latent": 0,
    "q_rope": 1,
    "c_latent": 2,
    "c_rope": 3,
    "page_table": 4,
    "seq_lens": 5,
    "out": 6,
    "lse": 7,
}
_REGION_ARGUMENTS = ("part_o", "part_lse", "part_flag", "p_dump", "stats_dump")
_UNIT = (1,)


@dataclass(frozen=True)
class _Launch:
    """What a call of a :class:`_Call` and of one class of ``max_seq_len``
    launches.  It holds the program and the workspace regions it reads (size
    in bytes, byte offset, dtype).  ``pick`` takes its arguments from the
    call's tensors, its regions and the constants: the scalars, the plan
    tensors and the grid."""

    program: CakeProgram
    regions: tuple[tuple[tuple[int], int, torch.dtype], ...]
    constants: tuple[Any, ...]
    pick: Callable[[tuple[Any, ...]], tuple[Any, ...]]


@dataclass(frozen=True)
class _Call:
    """What every check of the route found in a call's host-known values
    (:func:`_call_key`): its device, ``q_len``, the keys its page table holds,
    and the views of the query and cache it passes.  ``launches`` holds a
    :class:`_Launch` per class of ``max_seq_len`` (:meth:`launch_key`).  It
    holds no caller tensor."""

    device_index: int
    q_len: int
    max_keys: int
    # q_latent, q_rope (views of the query's bytes), c_latent, c_rope (of the
    # cache's).
    views: tuple[_Geometry, _Geometry, _Geometry, _Geometry]
    # _tile_classes(q_len, heads): the classes of max_seq_len (launch_key).
    tile_class: tuple[int, ...]
    launches: dict[tuple[int, int], _Launch]

    def launch_key(self, max_seq_len: int) -> tuple[int, int]:
        """The class of ``max_seq_len``: two lengths of one class give every
        token group the same tiles, so they take the same program, plan and
        grid.  Group ``g`` of the call holds ``ceil((L - q_len + 1 + last_g) /
        TILE)`` tiles at ``L = max(max_seq_len, q_len)`` keys (:func:`items`),
        that is ``k + 1 + (s + last_g) // TILE`` for ``divmod(L - q_len, TILE) ==
        (k, s)``: the class is ``(k, tile_class[s])``."""
        k, s = divmod(max(max_seq_len, self.q_len) - self.q_len, TILE)
        return k, self.tile_class[s]


# The route's calls by key, never more than _CALLS_MAX: past it the oldest key
# is dropped, and a call of it is checked again.  A _Call holds only host values
# and its launches' plan tensors, which _UNIFORM_PLANS keeps anyway.
_CALLS: dict[tuple[Any, ...], _Call] = {}
_CALLS_MAX = 1024


def _tile_classes(q_len: int, heads: int) -> tuple[int, ...]:
    """``[s]``: the least ``s'`` in ``0 .. TILE - 1`` at which every token
    group of the call holds the tiles it holds at ``s``
    (:meth:`_Call.launch_key`).  Group ``g``, whose last token is ``last_g``,
    holds ``k + 1 + (s + last_g) // TILE`` tiles."""
    per = ROWS // heads
    lasts = [min(q_len, (g + 1) * per) - 1 for g in range(-(-q_len // per))]
    first: dict[tuple[int, ...], int] = {}
    return tuple(
        first.setdefault(tuple((s + last) // TILE for last in lasts), s)
        for s in range(TILE)
    )


def _call_key(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    lse: Optional[torch.Tensor],
    bmm1_scale: Any,
    bmm2_scale: Any,
) -> tuple[Any, ...]:
    """Every value the route's checks and choices read, but the data pointers
    and ``max_seq_len``: each tensor's shape, strides, dtype and device, and
    the scales."""
    return (
        query.shape,
        query.stride(),
        query.dtype,
        query.device,
        kv_cache.shape,
        kv_cache.stride(),
        kv_cache.dtype,
        kv_cache.device,
        block_tables.shape,
        block_tables.stride(),
        block_tables.dtype,
        block_tables.device,
        seq_lens.shape,
        seq_lens.stride(),
        seq_lens.dtype,
        seq_lens.device,
        out.shape,
        out.stride(),
        out.dtype,
        out.device,
        workspace_buffer.shape,
        workspace_buffer.stride(),
        workspace_buffer.dtype,
        workspace_buffer.device,
        None if lse is None else (lse.shape, lse.stride(), lse.dtype, lse.device),
        bmm1_scale,
        bmm2_scale,
    )


def _geometry(view: torch.Tensor, base: torch.Tensor) -> _Geometry:
    return (
        tuple(view.shape),
        tuple(view.stride()),
        view.storage_offset() - base.storage_offset(),
    )


def _record(
    key: tuple[Any, ...],
    p: Problem,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    lse: Optional[torch.Tensor],
    workspace_buffer: torch.Tensor,
    device_index: int,
    max_seq_len: int,
    program: CakeProgram,
    values: dict[str, Any],
    regions: tuple[Region, ...],
    args: tuple[Any, ...],
) -> None:
    """Keep what a checked call found under its key, and what it launched
    under the class of its ``max_seq_len``.  ``args`` are the checked call's
    arguments: the kept launch picks the same values.  A call of no rows is
    not kept, nor one of a zero ``bmm2_scale``: ``-0.0 == 0.0`` as a key, but
    the two scale the output to different bits."""
    if p.rows == 0 or values["output_scale"] == 0.0:
        return
    call = _CALLS.get(key)
    if call is None:
        c3 = kv_cache.squeeze(1) if kv_cache.dim() == 4 else kv_cache
        call = _Call(
            device_index=device_index,
            q_len=p.q_len,
            max_keys=int(values["page_count"]) * p.page_size,
            views=(
                _geometry(p.q_latent, query),
                _geometry(p.q_rope, query),
                _geometry(p.c_latent, c3),
                _geometry(p.c_rope, c3),
            ),
            tile_class=_tile_classes(p.q_len, p.heads),
            launches={},
        )
    # The regions in use, in the order of the call's tuple; an absent lse
    # is the scratch region's first rows.
    used = [name for name in _REGION_ARGUMENTS if name in program.args]
    spans = {r.name: ((r.nbytes,), r.offset, r.dtype) for r in regions}
    region_spans = [spans[name] for name in used]
    position = dict(_FRESH)
    if lse is None:
        scratch = spans["lse_scratch"]
        position["lse"] = len(_FRESH) + len(region_spans)
        region_spans.append(((4 * p.rows,), scratch[1], torch.float32))
    for i, name in enumerate(used):
        position[name] = len(_FRESH) + i
    fresh = len(_FRESH) + len(region_spans)
    constants: list[Any] = []
    order = []
    for name, value in zip(program.args, args, strict=True):
        source = ARGUMENTS.get(name, name)
        if source in position:
            order.append(position[source])
            continue
        if isinstance(value, torch.Tensor) and source not in ("plan_index", "plan"):
            # A kept launch holds no tensor of the caller's.
            raise RuntimeError(f"{program.name}: {name} is not a call's argument")
        order.append(fresh + len(constants))
        constants.append(value)
    call.launches[call.launch_key(max_seq_len)] = _Launch(
        program=program,
        regions=tuple(region_spans),
        constants=tuple(constants),
        pick=operator.itemgetter(*order),
    )
    if key not in _CALLS:
        while len(_CALLS) >= _CALLS_MAX:
            _CALLS.pop(next(iter(_CALLS)), None)
        _CALLS[key] = call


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
    before_launch: Optional[Callable[[], None]] = None,
) -> torch.Tensor:
    """One decode call into the caller's ``out`` (and base-2 ``lse`` when
    given) on the current stream; ``max_seq_len`` must bound every
    ``seq_lens`` entry, and the plan covers ``max(max_seq_len, q_len)`` keys
    per request (module docstring).  ``before_launch`` runs after every check
    and the plan, just before the launch: a refused call never reaches it.

    A checked call keeps its key (:func:`_call_key`) and the class of its
    ``max_seq_len``.  A later call of both is one dict hit each.  It checks
    only what the key leaves out: the data pointers' alignment and
    ``max_seq_len`` against the page table.  Any other call, or one that
    fails those checks, takes the checked path, which refuses it by name."""
    try:
        if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
            raise TypeError  # refused by the checked path
        key = _call_key(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            out,
            workspace_buffer,
            lse,
            bmm1_scale,
            bmm2_scale,
        )
        call = _CALLS.get(key)
    except (AttributeError, TypeError):  # not a tensor, or an unhashable scale
        key, call = None, None
    if call is not None:
        n = int(max_seq_len)
        launch = call.launches.get(call.launch_key(n)) if n >= 0 else None
        if (
            launch is not None
            and n <= call.max_keys
            and query.data_ptr() % TMA_ALIGN == 0
            and kv_cache.data_ptr() % TMA_ALIGN == 0
            and out.data_ptr() % OUT_ALIGN == 0
            and workspace_buffer.data_ptr() % ALIGN == 0
        ):
            q = query.view(torch.uint8)
            c = kv_cache.view(torch.uint8)
            qo = q.storage_offset()
            co = c.storage_offset()
            ql, qr, cl, cr = call.views
            w = workspace_buffer
            if w.dtype is not torch.uint8:
                w = w.view(torch.uint8)
            wo = w.storage_offset()
            args = launch.pick(
                (
                    q.as_strided(ql[0], ql[1], qo + ql[2]),
                    q.as_strided(qr[0], qr[1], qo + qr[2]),
                    c.as_strided(cl[0], cl[1], co + cl[2]),
                    c.as_strided(cr[0], cr[1], co + cr[2]),
                    block_tables,
                    seq_lens,
                    out.view(torch.uint8),
                    None if lse is None else lse.view(-1),
                    *[
                        w.as_strided(size, _UNIT, wo + offset).view(dtype)
                        for size, offset, dtype in launch.regions
                    ],
                    *launch.constants,
                )
            )
            if before_launch is not None:
                before_launch()
            _launch(launch.program, args, call.device_index)
            return out
    return _checked_decode(
        key,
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
        before_launch=before_launch,
    )


def _checked_decode(
    key: Optional[tuple[Any, ...]],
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
    lse: Optional[torch.Tensor],
    before_launch: Optional[Callable[[], None]],
) -> torch.Tensor:
    """:func:`rubin_mla_fp8_paged_decode` with every check and choice made:
    the call is refused by name, or launched and kept under ``key``."""
    if query.device.type != "cuda":
        raise ValueError("query must be a CUDA tensor")
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    device_target(device_index)  # raises off an exported target
    p = _problem(query, kv_cache, out)
    max_seq_len = int(max_seq_len)
    if max_seq_len < 0:
        raise ValueError(f"max_seq_len must be non-negative, got {max_seq_len}")
    _check_tables(block_tables, seq_lens, p, query.device, max_seq_len)
    _check_lse(lse, p, query.device)
    s1, s2 = _checked_scales(bmm1_scale, bmm2_scale)
    if p.program is PAGE128:
        raise ValueError(
            "the Rubin Cake FP8 MLA decode plans page_size 128 from the actual KV "
            "lengths: call flashinfer.mla.prepare_cake_mla_fp8_paged_decode(..., "
            "seq_lens_host=...)"
        )
    p = replace(
        p,
        program=dealt_program(
            p.program, p.batch, p.q_len, p.heads, device_clusters(device_index)
        ),
    )
    # A request shorter than the query plans at q_len keys: its tokens that
    # see no key get zeros and -inf from the kernel, which reads the lengths.
    pl, plan_index, plan_segments = _uniform_plan(
        device_index,
        p.batch,
        p.q_len,
        p.heads,
        p.latent,
        max(max_seq_len, p.q_len),
        _deals(p.program),
        _whole(s2),
    )
    regions = _carve(workspace_buffer, pl.slots, p.rows, query.device)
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
    args = _arguments(p.program, values, _grid(pl.clusters))
    if key is not None:
        _record(
            key,
            p,
            query,
            kv_cache,
            lse,
            workspace_buffer,
            device_index,
            max_seq_len,
            p.program,
            values,
            workspace_layout(pl.slots, p.rows),
            args,
        )
    if before_launch is not None:
        before_launch()
    _launch(p.program, args, device_index)
    return out


class CakeRubinMlaFp8Decode:
    """Prepared launcher: validation, the host plan, the plan upload and the
    workspace carve at construction; ``launch`` allocates, synchronizes and
    reads nothing.  ``seq_lens_host`` (a host copy of ``seq_lens``) plans the
    actual lengths; without it every request is planned at ``max_seq_len``
    (each part stops at its request's length in the kernel).  A grouped
    program plans a length below ``q_len`` at ``q_len``, as the route does.
    The page-128 program plans the actual lengths only, so it needs
    ``seq_lens_host``.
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
        self.target = device_target(device_index)
        p = _problem(query, kv_cache, out)
        _check_lse(lse, p, query.device)
        s1, s2 = _checked_scales(bmm1_scale, bmm2_scale)
        if seq_lens_host is None and p.program is PAGE128:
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
        _check_tables(block_tables, seq_lens, p, query.device, max(lens, default=0))
        if p.program is not PAGE128:
            lens = tuple(max(n, p.q_len) for n in lens)
        self.clusters = (
            int(clusters) if clusters is not None else device_clusters(device_index)
        )
        p = replace(
            p,
            program=dealt_program(p.program, p.batch, p.q_len, p.heads, self.clusters),
        )
        self.plan = plan(
            lens,
            self.clusters,
            seq_q=p.q_len,
            heads=p.heads,
            latent=p.latent,
            deal=_deals(p.program),
            whole=_whole(s2),
        )
        device = query.device
        self.plan_index = torch.tensor(
            self.plan.index, dtype=torch.int32, device=device
        )
        self.plan_segments = torch.tensor(
            self.plan.segments, dtype=torch.int32, device=device
        )
        self.program = p.program
        self.problem = p
        self.out = out
        self.lse = lse
        regions = _carve(workspace_buffer, self.plan.slots, p.rows, device)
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
        self.grid = _grid(self.plan.clusters)
        self.args = _arguments(p.program, self.values, self.grid)

    def load(self) -> None:
        """Load (or JIT-build) the program; call once before timing."""
        self.program.load(self.target)

    def launch(self) -> torch.Tensor:
        """Enqueue the decode on the current stream."""
        _launch(self.program, self.args, self.device_index)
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
    """Why no program serves a call with these tensors, or ``None``: the
    refusal a call with them raises, of every check on the query, the cache
    and the output dtype (the other arguments are checked by the call)."""
    checked = _inputs(query, kv_cache, out_dtype)
    return checked if isinstance(checked, str) else None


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
    return PAGE128.target_for(torch.cuda.get_device_capability(index)) is not None


__all__ = [
    "DEALT",
    "GROUPED",
    "PAGE128",
    "CakeRubinMlaFp8Decode",
    "Plan",
    "Region",
    "dealt_program",
    "device_clusters",
    "device_target",
    "is_supported",
    "items",
    "plan",
    "plan_cost",
    "prepare_rubin_mla_fp8_paged_decode",
    "program_for",
    "route_buffers",
    "rubin_mla_fp8_paged_decode",
    "sm_count",
    "unsupported_reason",
    "workspace_bytes",
    "workspace_layout",
]
