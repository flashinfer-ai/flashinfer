"""Measured anchor table: complete launch configurations per (model, topology).

``tuned_table.json`` holds, for each tuned signature (hidden, intermediate,
top-k, experts) and EP topology, the configuration that
``tools/sm120_nvfp4_tuning/tune_table.py`` selected at token anchors. A token
count between anchors uses the anchor nearest in log space (the boundary is the
geometric midpoint), so every token count is covered; counts outside the anchor
range use the closest end anchor.

Topologies (110-SM SM120, DP1/TP1, 8-SM partition granularity):

* ``ep4_1numa``: EP4 inside one NUMA node (p2p_direct).
* ``ep8_2numa``: EP8 as 2 x 4 GPUs on two NUMA nodes. An entry's ``backend``
  is ``p2p_split`` (LSA + cross-NUMA shadow transport) or ``gin_hybrid``;
  its knobs are valid only for that backend.
* ``ep16_2x2numa``: EP16 over two hosts of 2 x 4 GPUs (P2P only inside a
  NUMA node, every other peer through GIN).
* ``ep<EP>_<H>h_d<D>``: any other layout, named by its structure: ``H`` hosts
  and ``D`` GPUs per P2P domain (one host's NUMA node), e.g. ``ep32_4h_d4`` for
  4 hosts x 8 GPUs on two NUMA nodes each. The three names above are these
  structures' historical aliases (``(4, 1, 4)``, ``(8, 1, 4)``, ``(16, 2, 4)``).

The structured names need the real layout, which callers attach with
``with_ep_layout`` (the runner does; the public API takes ``ep_num_hosts`` and
``ep_p2p_domain_size``). Without it the historical peer-count rules apply.

A table may carry ``device`` = [num_sms, Green Context min partition,
alignment]; tables without it were measured on 110-SM RTX PRO 5000 GPUs. A
lookup only uses tables of the running device, so tables tuned on one SM120
SKU never apply to another.

An entry may also carry ``owner_bf16``: the knobs measured for callers that
permit owner-grouped BF16 rounding (``numerical_contract="owner_bf16"``), which
replace ``knobs`` for those callers only (typically with rank-local combine,
knob ``rank_local_combine``); ``ordinary_topk`` callers keep ``knobs``. A
``rank_local_combine`` knob never applies to an ``ordinary_topk`` caller.

Knobs are the runner flags the tuner measured on top of the built-in
selection. The heuristic applies them as overrides (explicit caller overrides
win) with the geometry pinned to the configuration measured at the anchor.
Shapes, topologies or backends the table does not cover use the built-in
selector unchanged.
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

_PATH = Path(__file__).with_name("tuned_table.json")


@lru_cache(maxsize=1)
def _load() -> dict:
    # MEGAMOE_TUNED_TABLE=0 ignores the table (the tuner measures every trial
    # relative to the rule-based selection this way).
    if not _PATH.exists() or os.environ.get("MEGAMOE_TUNED_TABLE", "1") == "0":
        return dict(schema=1, tables=[])
    data = json.loads(_PATH.read_text())
    if data.get("schema") != 1:
        raise ValueError(f"{_PATH.name}: unsupported schema {data.get('schema')}")
    return data


# (EP size, same-domain peers, network peers) of the real NUMA-split layouts.
_SPLIT_LAYOUTS = {8: ("ep8_2numa", 3, 4), 16: ("ep16_2x2numa", 3, 12)}

# Historical names of (EP size, hosts, GPUs per P2P domain).
LEGACY_TOPOLOGIES = {(4, 1, 4): "ep4_1numa", (8, 1, 4): "ep8_2numa", (16, 2, 4): "ep16_2x2numa"}

# Device of tables without a ``device`` field: 110-SM RTX PRO 5000 GPUs with
# 8-SM Green Context partition granularity.
TABLE_DEVICE = (110, 8, 8)


def device_of(shape) -> Tuple[int, int, int]:
    return (shape.num_sms, shape.sm_min_partition, shape.sm_partition_alignment)


def table_device(table: dict) -> Tuple[int, int, int]:
    return tuple(table.get("device") or TABLE_DEVICE)


def ep_layout_name(ep: int, num_hosts: int, p2p_domain_size: int) -> str:
    """Topology key of an EP world of ``num_hosts`` hosts with
    ``p2p_domain_size`` GPUs per P2P domain."""
    return LEGACY_TOPOLOGIES.get((ep, num_hosts, p2p_domain_size)) or f"ep{ep}_{num_hosts}h_d{p2p_domain_size}"


def with_ep_layout(shape, *, num_hosts: int, p2p_domain_size: int):
    """Attach the real EP layout (before any p2p_split folding of the peer
    counts) to a heuristic input. These are plain attributes, not dataclass
    fields, so qualified policy records keyed by ``asdict(shape)`` still match."""
    if num_hosts > 0 and p2p_domain_size > 0:
        object.__setattr__(shape, "ep_num_hosts", int(num_hosts))
        object.__setattr__(shape, "ep_p2p_domain_size", int(p2p_domain_size))
    return shape


def _real_layout(shape):
    hosts = getattr(shape, "ep_num_hosts", 0)
    domain = getattr(shape, "ep_p2p_domain_size", 0)
    return (hosts, domain) if hosts > 0 and domain > 0 else None


def topology_of(shape) -> Optional[str]:
    """Topology key of a heuristic input, or None if no table can apply."""
    return layout_of(shape)


def layout_of(shape) -> Optional[str]:
    """Topology key of a heuristic input on any device (DP1/TP1), or None."""
    if (shape.data_parallel_size, shape.tensor_parallel_size) != (1, 1):
        return None
    ep, same, cross = (shape.expert_parallel_size, shape.ep_same_numa_peer_count,
                       shape.ep_cross_numa_peer_count)
    real = _real_layout(shape)
    if real is not None:
        return ep_layout_name(ep, *real)
    if ep == 4 and (same, cross) == (3, 0) and not getattr(shape, "ep_numa_split", False):
        return "ep4_1numa"
    if ep in _SPLIT_LAYOUTS:
        name, real_same, real_cross = _SPLIT_LAYOUTS[ep]
        # p2p_split folds the network peers into one P2P group (the runner
        # passes ep-1 same-domain / 0 network peers); that view is the split mode.
        split = getattr(shape, "ep_numa_split", None)
        if split is None:
            split = (same, cross) == (ep - 1, 0)
        if (same, cross) == ((ep - 1, 0) if split else (real_same, real_cross)):
            return name
    return None


def _folded(shape) -> bool:
    ep = shape.expert_parallel_size
    folded = (shape.ep_same_numa_peer_count, shape.ep_cross_numa_peer_count) == (ep - 1, 0)
    real = _real_layout(shape)
    if real is not None:
        return folded and real[1] < ep
    return getattr(shape, "ep_numa_split", folded)


def nearest_entry(signature: Tuple[int, int, int, int], topology: str, tokens: int,
                  device: Tuple[int, int, int] = TABLE_DEVICE) -> Optional[dict]:
    for table in _load().get("tables", []):
        if (tuple(table["signature"]) == tuple(signature) and table["topology"] == topology
                and table_device(table) == tuple(device)):
            entries = table["entries"]
            if not entries:
                return None
            return min(entries, key=lambda e: (abs(math.log(tokens) - math.log(e["tokens"])), e["tokens"]))
    return None


def has_table(signature: Tuple[int, int, int, int], topology: str,
              device: Tuple[int, int, int] = TABLE_DEVICE) -> bool:
    """Whether (signature, topology, device) has a table with anchors."""
    return nearest_entry(signature, topology, 1, device) is not None


def table_key(shape) -> dict:
    """The (signature, topology, device) a lookup for this shape uses."""
    return dict(signature=[shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts],
                topology=layout_of(shape), device=list(device_of(shape)))


def for_contract(entry: Optional[dict], contract: Optional[str]) -> Optional[dict]:
    """``entry`` with the knobs that apply under ``contract``: its ``owner_bf16``
    knobs for owner_bf16 callers where present, else its ``knobs``."""
    if entry is None or contract != "owner_bf16" or entry.get("owner_bf16") is None:
        return entry
    return dict(entry, knobs=entry["owner_bf16"])


def lookup(shape, contract: Optional[str] = None) -> Optional[dict]:
    """The anchor entry for this shape and its effective backend (knobs for
    the numerical ``contract``, see ``for_contract``), or None."""
    topology = topology_of(shape)
    if topology is None or shape.tokens_per_rank <= 0:
        return None
    signature = (shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts)
    entry = for_contract(nearest_entry(signature, topology, shape.tokens_per_rank, device_of(shape)), contract)
    if entry is None:
        return None
    real = _real_layout(shape)
    cross_domain = real[1] < shape.expert_parallel_size if real is not None else topology != "ep4_1numa"
    if cross_domain:
        want = "p2p_split" if _folded(shape) else "gin_hybrid"
        if entry["knobs"].get("backend", "gin_hybrid") != want:
            return None  # knobs were tuned for the other backend
    return entry


SPLIT_MAX_EXPERTS_PER_RANK = 64  # forwarder completion mask is 64-bit

# Backend rule for a cross-NUMA EP world without an explicit backend and
# without a table anchor (any device): p2p_split (LSA + cross-NUMA shadow
# transport) up to SPLIT_RULE_MAX_TOKENS tokens per rank, gin_hybrid above
# when the driver can run it (``runtime.driver_caps``), else p2p_split. The
# hybrid rings are validated on one host only (EP <= HYBRID_MAX_EP); EP16 is
# always p2p_split. Measured on 110-SM EP8 (default knobs, EP8 tables
# bypassed, cold L2, ABBA p50, gin_hybrid vs p2p_split): DSv4.1 T512/1024/
# 2048/4096/8192/16384/24576 +22/-9/+206/+77/-24/-25/-27 %, GLM5.3
# -4/-14/+121/+187/-6/-20/-27 %, DSv4-Flash +4/-11/+3/+167/+44/-7/-23 %:
# the hybrid collapses (and jitters) at 2048-4096 and wins near 1024 and above
# 8192 for all three; at 8192 it wins DSv4.1/GLM5.3 (-24/-6 %) but loses
# DSv4-Flash (+44 %), so the rule switches above 8192. RESULTS.md has the table.
SPLIT_RULE_MAX_TOKENS = 8192
HYBRID_MAX_EP = 8


def hybrid_available(shape) -> bool:
    """Whether the GIN-ring hybrid can run for this world on this driver."""
    if shape.expert_parallel_size > HYBRID_MAX_EP:
        return False
    from .runtime.driver_caps import hybrid_sm_split_available

    return hybrid_sm_split_available()


def rule_backend(shape) -> Optional[str]:
    """The untabulated cross-NUMA rule: ``p2p_split`` up to
    ``SPLIT_RULE_MAX_TOKENS`` tokens per rank (every size at EP16),
    ``gin_hybrid`` above when the hybrid can run, else ``p2p_split``; None
    when neither can serve the world (more than 64 experts per rank and no
    hybrid)."""
    split_ok = shape.num_total_experts // shape.expert_parallel_size <= SPLIT_MAX_EXPERTS_PER_RANK
    if split_ok and (shape.tokens_per_rank <= SPLIT_RULE_MAX_TOKENS
                     or shape.expert_parallel_size > HYBRID_MAX_EP):
        return "p2p_split"
    if hybrid_available(shape):
        return "gin_hybrid"
    return "p2p_split" if split_ok else None


def preferred_ep8_backend(shape) -> Optional[str]:
    """``p2p_split`` / ``gin_hybrid`` for an EP shape with peers outside its
    P2P domain (network peers not yet folded), on any device: the nearest
    anchor's backend of this device's table (a ``gin_hybrid`` anchor reads
    ``p2p_split`` where the hybrid cannot run), else ``rule_backend``. None when
    the shape has no cross-domain peers or no backend can serve it. Validated
    layouts: EP8 2 x 4 and EP16 2 x (2 x 4); others use the same rule."""
    if shape.ep_cross_numa_peer_count <= 0 or _folded(shape):
        return None
    topology = topology_of(shape)
    if topology is not None:
        signature = (shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts)
        entry = nearest_entry(signature, topology, shape.tokens_per_rank, device_of(shape))
        if entry is not None:
            backend = entry["knobs"].get("backend", "gin_hybrid")
            if backend == "gin_hybrid" and not hybrid_available(shape):
                split_ok = (shape.num_total_experts // shape.expert_parallel_size
                            <= SPLIT_MAX_EXPERTS_PER_RANK)
                return "p2p_split" if split_ok else None
            return backend
    return rule_backend(shape)


def overrides_for(knobs: dict) -> dict:
    """Map table knobs to ``MegaMoEHeuristicOverrides`` field values."""
    out = {}
    if knobs.get("backend") == "gin_hybrid":
        out["comm_backend"] = "gin_hybrid"
    if knobs.get("k1_n") is not None:
        out["k1_tile"] = (int(knobs.get("k1_m", 64)), int(knobs["k1_n"]), 128)
    if knobs.get("k2_n") is not None:
        out["k2_tile"] = (int(knobs.get("k2_m", 64)), int(knobs["k2_n"]), 128)
    for key in ("k1_ctas_per_sm", "k2_launch_factor", "weight_prefetch_ahead", "xnuma_fsplit", "k1_stages", "k2_stages", "k2_warps",
                "dispatch_warps"):
        if knobs.get(key) is not None:
            out[key] = int(knobs[key])
    if knobs.get("k2_ready_queue_bundle") is not None:
        out["ready_queue_bundle"] = int(knobs["k2_ready_queue_bundle"])
    for key in ("k2_tail_reclaim", "dispatch_rank_cache", "dispatch_compute_overlap", "rank_local_combine"):
        if knobs.get(key) is not None:
            out[key] = knobs[key] == "on"
    sms = knobs.get("sms")
    if sms is not None:
        if len(sms) == 2:
            sms = (sms[0], 0, 0, sms[1])
        out.update(zip(("k1_sms", "tx_sms", "rx_sms", "k2_sms"), (int(v) for v in sms)))
    return out


def utility_for(shape, generic_decode_preset: bool = True, config=None,
                contract: Optional[str] = None) -> Optional[bool]:
    """FC1 utility postprocess measured with the anchor's configuration (or
    set by the generic decode preset, where the resolved ``config`` has an
    N16/N32 K1 tile), or None."""
    entry = lookup(shape, contract)
    knobs = entry["knobs"] if entry is not None else None
    if knobs is None and generic_decode_preset:
        from .heuristic import generic_decode_knobs

        knobs = generic_decode_knobs(shape)
        if knobs is not None and (config is None or config.k1_tile[1] not in (16, 32)
                                  or config.k1_compact_tokens):
            return None
    if knobs is None or knobs.get("fc1_utility_postprocess") is None:
        return None
    return knobs["fc1_utility_postprocess"] == "on"


def eviction_for(shape, contract: Optional[str] = None,
                 generic_decode_preset: bool = True) -> tuple[Optional[str], Optional[str]]:
    """Return (weight_eviction_policy, activation_eviction_policy) from the
    matched tuned_table entry (or generic decode preset), or (None, None)."""
    entry = lookup(shape, contract)
    knobs = entry["knobs"] if entry is not None else None
    if knobs is None and generic_decode_preset:
        from .heuristic import generic_decode_knobs

        knobs = generic_decode_knobs(shape)
    if knobs is None:
        return (None, None)
    return (knobs.get("weight_eviction_policy"), knobs.get("activation_eviction_policy"))


__all__ = ["eviction_for", "for_contract", "LEGACY_TOPOLOGIES", "SPLIT_RULE_MAX_TOKENS", "TABLE_DEVICE", "device_of", "ep_layout_name",
           "hybrid_available", "layout_of", "lookup", "nearest_entry", "overrides_for", "preferred_ep8_backend",
           "rule_backend", "table_device", "table_key", "topology_of", "utility_for", "with_ep_layout"]
