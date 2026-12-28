"""Shared pure-Python tuning search space for SM120 NVFP4 Split-MegaMoE.

Zero torch / CUDA / FlashInfer dependencies: imported both by the standalone
``tools/sm120_nvfp4_tuning/tune_table.py`` anchor tuner and by the FlashInfer
offline tuner ``flashinfer.moe_ep.backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cutedsl.tuner``
so candidate legality and search dimensions never drift.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

REFERENCE_SMS = 110
LEGACY_TOPOLOGIES: dict[str, tuple[int, int, int]] = {
    "ep4_1numa": (4, 1, 4),
    "ep8_2numa": (8, 1, 4),
    "ep16_2x2numa": (16, 2, 4),
}
SMS_110: tuple[tuple[int, int, int, int], ...] = (
    (72, 0, 0, 38),
    (64, 0, 0, 46),
    (80, 0, 0, 30),
    (88, 0, 0, 22),
)
SMS_110_HYBRID: tuple[tuple[int, int, int, int], ...] = (
    (56, 8, 8, 38),
    (48, 16, 16, 30),
    (64, 8, 8, 30),
)


def parse_topology(name: str) -> tuple[int, int, int]:
    """(EP size, hosts, GPUs per P2P domain) of a tuned_table topology key."""
    if name in LEGACY_TOPOLOGIES:
        return LEGACY_TOPOLOGIES[name]
    m = re.fullmatch(r"ep(\d+)_(\d+)h_d(\d+)", name or "")
    if not m:
        raise ValueError(f"unknown topology key {name!r}")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def scale_sms(
    split: Sequence[int],
    device: Sequence[int],
) -> Optional[tuple[int, int, int, int]]:
    """Scale a 110-SM (k1, tx, rx, k2) split to ``device`` = (SMs, min partition, alignment)."""
    if tuple(device) == (REFERENCE_SMS, 8, 8):
        return (int(split[0]), int(split[1]), int(split[2]), int(split[3]))
    sms, min_part, align = int(device[0]), int(device[1]), int(device[2])
    k1, tx, rx, _ = (int(v) for v in split)
    tx_s = max(min_part, round(tx * sms / REFERENCE_SMS / align) * align) if tx else 0
    rx_s = max(min_part, round(rx * sms / REFERENCE_SMS / align) * align) if rx else 0
    k1_s = max(min_part, round(k1 * sms / REFERENCE_SMS / align) * align)
    k2_s = sms - k1_s - tx_s - rx_s
    if k2_s < min_part:
        return None
    return (k1_s, tx_s, rx_s, k2_s)


def known_invalid(
    knobs: dict[str, Any],
    ep: int = 8,
    *,
    tokens: Optional[int] = None,
    numerical_contract: str = "owner_bf16",
) -> bool:
    """Return True for knob combinations that hang or fail kernel validation."""
    del ep
    backend = knobs.get("backend") or knobs.get("comm_backend")
    k1_m = knobs.get("k1_m")
    k1_n = knobs.get("k1_n")
    k2_m = knobs.get("k2_m")
    k2_n = knobs.get("k2_n")
    k1_stages = knobs.get("k1_stages")
    k2_stages = knobs.get("k2_stages")
    k2_warps = knobs.get("k2_warps")
    k2_lf = knobs.get("k2_launch_factor")
    k2_reclaim = knobs.get("k2_tail_reclaim")
    fc1_util = knobs.get("fc1_utility_postprocess")
    rlc = knobs.get("rank_local_combine")
    fused = knobs.get("fused_single_kernel")
    fused_tile_n = knobs.get("fused_tile_n")

    if k2_lf == 2:
        if k2_warps == 12 or (k2_n is not None and int(k2_n) > 32) or k2_m == 128:
            return True
        if k2_reclaim in ("off", False) and k2_n == 16:
            return True
    if k1_m == 128 or k2_m == 128:
        if numerical_contract == "ordinary_topk" or backend in ("gin_hybrid", "gin"):
            return True
        if k2_m == 128 and k2_warps is not None and int(k2_warps) != 12:
            return True
        if k1_m == 128 and k1_n is not None and int(k1_n) not in (64, 128):
            return True
        if k2_m == 128 and k2_n is not None and int(k2_n) not in (64, 128):
            return True
        if k1_m == 128 and knobs.get("k1_ctas_per_sm") == 2:
            return True
        if k1_m == 128 and k1_n == 128 and k1_stages is not None and int(k1_stages) > 2:
            return True
        if k2_m == 128 and k2_stages is not None and int(k2_stages) > 4:
            return True
    if k2_stages is not None:
        if int(k2_stages) not in (1, 2, 3, 4, 5):
            return True
        if int(k2_stages) == 5 and (k2_m == 128 or (k2_n is not None and int(k2_n) > 32)):
            return True
        if int(k2_stages) == 4 and k2_m != 128 and k2_n is not None and int(k2_n) > 32:
            return True
    if fc1_util in ("on", True) and (k1_m == 128 or k1_n not in (None, 16, 32)):
        return True
    if rlc in ("on", True):
        if numerical_contract == "ordinary_topk":
            return True
        if backend in ("gin_hybrid", "gin") or fused in ("on", True):
            return True
    if fused_tile_n is not None and int(fused_tile_n) not in (16, 32, 64):
        return True
    if fused in ("on", True):
        if backend in ("gin_hybrid", "gin") or k1_m == 128 or k2_m == 128:
            return True
        if tokens is not None and tokens > 64:
            return True
    return False


def starting_presets(
    cross_domain: bool,
    tokens: int,
    backends: Sequence[str],
    *,
    numerical_contract: str = "ordinary_topk",
) -> dict[str, dict[str, Any]]:
    """Named starting presets for standalone coordinate-descent tuning."""
    out: dict[str, dict[str, Any]] = {}
    for backend in backends:
        b = backend if cross_domain else None
        out[f"default_{backend}"] = {"backend": b}
        decode: dict[str, Any] = {
            "backend": b,
            "k1_n": 16,
            "k2_n": 32,
            "k2_warps": 8,
            "k2_launch_factor": 2,
            "fc1_utility_postprocess": "on",
        }
        if backend != "gin_hybrid":
            decode.update(k1_ctas_per_sm=2, k2_tail_reclaim="on")
        out[f"decode_{backend}"] = decode
        if numerical_contract == "owner_bf16" and tokens >= 256 and backend != "gin_hybrid":
            out[f"prefill_m128_{backend}"] = {
                "backend": b,
                "k1_m": 128,
                "k1_n": 128,
                "k2_m": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 4,
                "k2_warps": 12,
                "k2_tail_reclaim": "on",
                "rank_local_combine": "on",
                "weight_prefetch_ahead": 0,
            }
    return out


def coordinate_dimensions(
    layout: tuple[int, int, int],
    device: Sequence[int],
    tokens: int,
    backend: Optional[str],
    backends: Sequence[str],
    *,
    numerical_contract: str = "ordinary_topk",
) -> list[tuple[str, list[Any]]]:
    """Coordinate-descent knob axes for standalone ``tune_table.py``."""
    ep, hosts, domain = layout
    cross = domain < ep
    big = [128] if tokens >= 256 else []
    dims: list[tuple[str, list[Any]]] = []
    if cross and len(backends) > 1:
        dims.append(("backend", list(backends)))
    sms_base = SMS_110 if backend != "gin_hybrid" else SMS_110_HYBRID
    if numerical_contract == "owner_bf16" and tokens >= 256 and backend != "gin_hybrid":
        dims.append(("k1_m", [64, 128]))
    dims.append(("k1_n", [16, 32, 64] + big))
    if numerical_contract == "owner_bf16" and tokens >= 256 and backend != "gin_hybrid":
        dims.append(("k2_m", [64, 128]))
    dims.append(("k2_n", [16, 32, 64] + big))
    dims += [
        ("k2_warps", [8, 12]),
        ("k1_ctas_per_sm", [1, 2]),
        ("k2_launch_factor", [1, 2]),
        ("weight_prefetch_ahead", [0, 4, 8]),
        ("k1_stages", [None, 2, 3, 4]),
        ("k2_stages", [None, 2, 3, 4, 5] if tokens <= 64 else [None, 2, 3, 4]),
        ("k2_ready_queue_bundle", [1, 2] if tokens <= 128 else [2, 4, 8]),
        ("sms", [None] + [v for v in (scale_sms(x, device) for x in sms_base) if v]),
        ("k2_tail_reclaim", ["on", "off"]),
        ("fc1_utility_postprocess", ["on", "off"]),
        ("weight_eviction_policy", ["evict_first", "default"]),
        ("activation_eviction_policy", ["evict_last", "default"]),
    ]
    if numerical_contract == "owner_bf16" and backend != "gin_hybrid":
        dims.append(("rank_local_combine", ["on", "off"]))
    if backend != "gin_hybrid":
        dims.append(("dispatch_warps", [1, 2, 4]))
        dims.append(("dispatch_rank_cache", ["on", "off"]))
        if cross:
            dims.append(("xnuma_fsplit", [2, 4, 1]))
            if tokens >= 16:
                dims.append(("xnuma_chunks", [0, 2, 4, 8]))
            if tokens <= 64:
                dims.append(("fused_single_kernel", ["on", "off"]))
                dims.append(("fused_tile_n", [16, 32]))
        if tokens <= 128:
            if hosts == 1 and ep <= 8:
                dims.append(("push_dispatch", ["off"] if tokens <= 64 else ["on"]))
                dims.append(("k1_t0_prefetch", [0] if tokens <= 64 else [64]))
            elif tokens <= 64:
                dims.append(("push_dispatch", ["on"]))
        if hosts > 1:
            dims.append(("xnuma_pack", ["on", "off"]))
    return dims


def table_knobs_to_shim_knobs(
    knobs: dict[str, Any],
    *,
    allowed_fields: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Translate ``tuned_table.json`` knob names to FlashInfer NVFP4 shim ``config.knobs``."""
    out: dict[str, Any] = {}
    backend = knobs.get("backend") or knobs.get("comm_backend")
    if backend == "gin_hybrid":
        out["comm_backend"] = "gin"
    elif backend in ("p2p_direct", "p2p_split", "gin"):
        out["comm_backend"] = backend
    if knobs.get("k1_tile") is not None:
        out["k1_tile"] = tuple(int(v) for v in knobs["k1_tile"])
    elif knobs.get("k1_n") is not None:
        out["k1_tile"] = (int(knobs.get("k1_m", 64)), int(knobs["k1_n"]), 128)
    if knobs.get("k2_tile") is not None:
        out["k2_tile"] = tuple(int(v) for v in knobs["k2_tile"])
    elif knobs.get("k2_n") is not None:
        out["k2_tile"] = (int(knobs.get("k2_m", 64)), int(knobs["k2_n"]), 128)
    for key in (
        "k1_ctas_per_sm",
        "k2_launch_factor",
        "k1_stages",
        "k2_stages",
        "k2_warps",
        "weight_prefetch_ahead",
        "xnuma_fsplit",
        "xnuma_chunks",
        "dispatch_warps",
        "k1_t0_prefetch",
        "fused_tile_n",
    ):
        if knobs.get(key) is not None:
            out[key] = int(knobs[key])
    bundle = knobs.get("ready_queue_bundle", knobs.get("k2_ready_queue_bundle"))
    if bundle is not None:
        out["ready_queue_bundle"] = int(bundle)
    for key in (
        "k2_tail_reclaim",
        "dispatch_rank_cache",
        "dispatch_compute_overlap",
        "rank_local_combine",
        "fc1_utility_postprocess",
        "push_dispatch",
        "fused_single_kernel",
    ):
        val = knobs.get(key)
        if val is not None:
            out[key] = val if isinstance(val, bool) else (val == "on")
    for key in ("weight_eviction_policy", "activation_eviction_policy"):
        if knobs.get(key) is not None:
            out[key] = str(knobs[key])
    sms = knobs.get("sms")
    if sms is not None:
        if len(sms) == 2:
            sms = (sms[0], 0, 0, sms[1])
        for name, value in zip(("k1_sms", "tx_sms", "rx_sms", "k2_sms"), sms):
            out[name] = int(value)
    else:
        for name in ("k1_sms", "tx_sms", "rx_sms", "k2_sms"):
            if knobs.get(name) is not None:
                out[name] = int(knobs[name])
    if allowed_fields is not None:
        out = {k: v for k, v in out.items() if k in allowed_fields}
    return out


def shim_knobs_to_table_knobs(
    knobs: dict[str, Any],
    *,
    include_backend: bool = False,
) -> dict[str, Any]:
    """Translate FlashInfer NVFP4 shim ``config.knobs`` back to ``tuned_table.json`` format."""
    out: dict[str, Any] = {}
    if include_backend and knobs.get("comm_backend") is not None:
        b = str(knobs["comm_backend"])
        out["backend"] = "gin_hybrid" if b == "gin" else b
    if knobs.get("k1_tile") is not None:
        m, n, _ = knobs["k1_tile"]
        if int(m) != 64:
            out["k1_m"] = int(m)
        out["k1_n"] = int(n)
    if knobs.get("k2_tile") is not None:
        m, n, _ = knobs["k2_tile"]
        if int(m) != 64:
            out["k2_m"] = int(m)
        out["k2_n"] = int(n)
    for key in (
        "k1_ctas_per_sm",
        "k2_launch_factor",
        "k1_stages",
        "k2_stages",
        "k2_warps",
        "weight_prefetch_ahead",
        "xnuma_fsplit",
        "xnuma_chunks",
        "dispatch_warps",
        "k1_t0_prefetch",
        "fused_tile_n",
    ):
        if knobs.get(key) is not None:
            out[key] = int(knobs[key])
    if knobs.get("ready_queue_bundle") is not None:
        out["k2_ready_queue_bundle"] = int(knobs["ready_queue_bundle"])
    for key in (
        "k2_tail_reclaim",
        "dispatch_rank_cache",
        "dispatch_compute_overlap",
        "rank_local_combine",
        "fc1_utility_postprocess",
        "push_dispatch",
        "fused_single_kernel",
    ):
        if knobs.get(key) is not None:
            out[key] = "on" if bool(knobs[key]) else "off"
    for key in ("weight_eviction_policy", "activation_eviction_policy"):
        if knobs.get(key) is not None:
            out[key] = str(knobs[key])
    if knobs.get("k1_sms") is not None and knobs.get("k2_sms") is not None:
        out["sms"] = [
            int(knobs["k1_sms"]),
            int(knobs.get("tx_sms", 0)),
            int(knobs.get("rx_sms", 0)),
            int(knobs["k2_sms"]),
        ]
    return out


def flashinfer_candidates(
    *,
    tokens: int,
    ep: int,
    n_cross: int,
    experts_per_rank: int,
    num_sms: int = REFERENCE_SMS,
    sm_min_partition: int = 8,
    sm_partition_alignment: int = 8,
    hybrid_ok: bool = False,
    allowed_fields: Optional[set[str]] = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate compact, legal ``(name, shim_knobs)`` candidates for FlashInfer offline tuning."""
    device = (num_sms, sm_min_partition, sm_partition_alignment)
    is_cross = n_cross > 0
    split_ok = is_cross and experts_per_rank <= 64
    base_backend: dict[str, Any] = {"backend": "p2p_split"} if split_ok else {}

    sms_88 = scale_sms((88, 0, 0, 22), device)
    sms_80 = scale_sms((80, 0, 0, 30), device)
    sms_72 = scale_sms((72, 0, 0, 38), device)
    sms_64 = scale_sms((64, 0, 0, 46), device)
    sms_hyb_56 = scale_sms((56, 8, 8, 38), device)
    sms_hyb_64 = scale_sms((64, 8, 8, 30), device)

    raw: list[tuple[str, dict[str, Any]]] = [("default", {})]

    if tokens <= 256:
        if split_ok and tokens <= 16:
            raw.append(("fused_b3_on", {**base_backend, "fused_single_kernel": "on"}))
            raw.append(("fused_b3_off", {**base_backend, "fused_single_kernel": "off"}))
        elif split_ok and tokens <= 64:
            raw.append(("fused_b3_n32", {**base_backend, "fused_single_kernel": "on", "fused_tile_n": 32}))
        if tokens <= 32:
            raw.append((
                "decode_n16_n32_s5_80_30",
                {
                    **base_backend,
                    "k1_n": 16,
                    "k2_n": 32,
                    "k2_warps": 8,
                    "k1_ctas_per_sm": 2,
                    "k2_launch_factor": 2,
                    "k1_stages": 3,
                    "k2_stages": 5,
                    "weight_prefetch_ahead": 4,
                    "fc1_utility_postprocess": "on",
                    "weight_eviction_policy": "evict_first",
                    "k2_tail_reclaim": "on",
                    "k2_ready_queue_bundle": 2,
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
        raw.append((
            "decode_n16_n32_dual_80_30",
            {
                **base_backend,
                "k1_n": 16,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_ctas_per_sm": 2,
                "k2_launch_factor": 2,
                "k1_stages": 3,
                "k2_stages": 2,
                "weight_prefetch_ahead": 4,
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n16_n16_dual_80_30",
            {
                **base_backend,
                "k1_n": 16,
                "k2_n": 16,
                "k2_warps": 8,
                "k1_ctas_per_sm": 2,
                "k2_launch_factor": 2,
                "k1_stages": 3,
                "k2_stages": 3,
                "weight_prefetch_ahead": 4,
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 1,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n16_n32_88_22",
            {
                **base_backend,
                "k1_n": 16,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_ctas_per_sm": 2,
                "k2_launch_factor": 2,
                "k1_stages": 4,
                "weight_prefetch_ahead": 4,
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_88)} if sms_88 else {}),
            },
        ))
        raw.append((
            "decode_n32_n32_s3_72_38",
            {
                **base_backend,
                "k1_n": 32,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_ctas_per_sm": 1,
                "k2_launch_factor": 1,
                "k1_stages": 3,
                "k2_stages": 3,
                "weight_prefetch_ahead": 4,
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_72)} if sms_72 else {}),
            },
        ))
        raw.append((
            "decode_n32_n32_w12_64_46",
            {
                **base_backend,
                "k1_n": 32,
                "k2_n": 32,
                "k2_warps": 12,
                "k1_stages": 3,
                "k2_stages": 2,
                "weight_prefetch_ahead": 8,
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_64)} if sms_64 else {}),
            },
        ))
        if split_ok:
            raw.append((
                "decode_n16_n32_fsplit4",
                {
                    **base_backend,
                    "k1_n": 16,
                    "k2_n": 32,
                    "k2_warps": 8,
                    "k1_ctas_per_sm": 2,
                    "k2_launch_factor": 2,
                    "k1_stages": 3,
                    "xnuma_fsplit": 4,
                    "weight_prefetch_ahead": 4,
                    "k2_tail_reclaim": "on",
                    "k2_ready_queue_bundle": 2,
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
        if not is_cross:
            raw.append((
                "decode_n32_rlc_on",
                {
                    "k1_n": 32,
                    "k2_n": 32,
                    "k2_warps": 8,
                    "k1_stages": 3,
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
    else:
        # Prefill regime (T > 256): N64/N128 tiles, SM splits, optional gin_hybrid on cross-NUMA.
        raw.append((
            "prefill_n64_n64_s3_72_38",
            {
                **base_backend,
                "k1_n": 64,
                "k2_n": 64,
                "k1_stages": 3,
                "k2_stages": 3,
                "k2_warps": 8,
                "k2_ready_queue_bundle": 2,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_72)} if sms_72 else {}),
            },
        ))
        raw.append((
            "prefill_n64_n64_w12_64_46",
            {
                **base_backend,
                "k1_n": 64,
                "k2_n": 64,
                "k1_stages": 3,
                "k2_stages": 2,
                "k2_warps": 12,
                "k2_ready_queue_bundle": 4,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_64)} if sms_64 else {}),
            },
        ))
        if tokens >= 1024:
            raw.append((
                "prefill_n128_n128_s2_72_38",
                {
                    **base_backend,
                    "k1_n": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))
            raw.append((
                "prefill_n128_n128_s2_80_30",
                {
                    **base_backend,
                    "k1_n": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "weight_prefetch_ahead": 4,
                    "k2_ready_queue_bundle": 2,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
        if split_ok:
            raw.append((
                "prefill_n64_fsplit4",
                {
                    **base_backend,
                    "k1_n": 64,
                    "k2_n": 64,
                    "k1_stages": 3,
                    "k2_stages": 3,
                    "k2_warps": 8,
                    "xnuma_fsplit": 4,
                    "k2_ready_queue_bundle": 2,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))
        if is_cross and hybrid_ok and ep <= 8:
            raw.append((
                "prefill_gin_n64_56_38",
                {
                    "backend": "gin_hybrid",
                    "k1_n": 64,
                    "k2_n": 64,
                    "k1_stages": 3,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_hyb_56)} if sms_hyb_56 else {}),
                },
            ))
            if tokens >= 1024:
                raw.append((
                    "prefill_gin_n128_64_30",
                    {
                        "backend": "gin_hybrid",
                        "k1_n": 128,
                        "k2_n": 128,
                        "k1_stages": 2,
                        "k2_stages": 2,
                        "k2_warps": 8,
                        "k2_ready_queue_bundle": 4,
                        "k2_tail_reclaim": "on",
                        **({"sms": list(sms_hyb_64)} if sms_hyb_64 else {}),
                    },
                ))
        raw.append((
            "prefill_m128_n128_w12_s4_rlc_on",
            {
                **base_backend,
                "k1_m": 128,
                "k1_n": 128,
                "k2_m": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 4,
                "k2_warps": 12,
                "k2_tail_reclaim": "on",
                "rank_local_combine": "on",
                "weight_prefetch_ahead": 0,
                "dispatch_warps": 1 if ep <= 8 else 4,
                **({"sms": list(sms_64)} if sms_64 else {}),
            },
        ))
        raw.append((
            "prefill_m128_n128_w12_s4_rlc_72_38",
            {
                **base_backend,
                "k1_m": 128,
                "k1_n": 128,
                "k2_m": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 4,
                "k2_warps": 12,
                "k2_tail_reclaim": "on",
                "rank_local_combine": "on",
                "weight_prefetch_ahead": 0,
                "dispatch_warps": 1 if ep <= 8 else 4,
                **({"sms": list(sms_72)} if sms_72 else {}),
            },
        ))
        if not is_cross:
            raw.append((
                "prefill_n128_rlc_on",
                {
                    "k1_n": 128 if tokens >= 1024 else 64,
                    "k2_n": 128 if tokens >= 1024 else 64,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))

    out: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[tuple[str, Any], ...]] = set()
    for name, table_knobs in raw:
        if table_knobs and known_invalid(
            table_knobs, ep, tokens=tokens, numerical_contract="owner_bf16"
        ):
            continue
        shim = table_knobs_to_shim_knobs(table_knobs, allowed_fields=allowed_fields)
        key = tuple(sorted(shim.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append((name, shim))
    return out


__all__ = [
    "LEGACY_TOPOLOGIES",
    "REFERENCE_SMS",
    "SMS_110",
    "SMS_110_HYBRID",
    "coordinate_dimensions",
    "flashinfer_candidates",
    "known_invalid",
    "parse_topology",
    "scale_sms",
    "shim_knobs_to_table_knobs",
    "starting_presets",
    "table_knobs_to_shim_knobs",
]
