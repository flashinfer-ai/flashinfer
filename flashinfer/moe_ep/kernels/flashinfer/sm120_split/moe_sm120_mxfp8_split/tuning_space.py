"""Shared pure-Python tuning search space for SM120 W4A8 Split-MegaMoE.

Zero torch / CUDA / FlashInfer dependencies: imported both by the standalone
``tools/sm120_w8a8_tuning/tune_table.py`` anchor tuner and by the FlashInfer
offline tuner ``flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cutedsl.tuner``
so candidate legality and search dimensions never drift.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

REFERENCE_SMS = 110

# Mirrors heuristic.GENERIC_DECODE_KNOBS / GENERIC_DECODE_SM_PARTITION.
GENERIC_DECODE_KNOBS: dict[str, Any] = {
    "k1_stages": 3,
    "k2_tail_reclaim": "on",
    "fc1_utility_postprocess": "on",
    "weight_eviction_policy": "evict_first",
}
GENERIC_DECODE_SMS: tuple[int, int, int, int] = (80, 0, 0, 30)
GENERIC_DECODE_MAX_TOKENS = 128

TOPOLOGIES: dict[str, tuple[int, bool]] = {  # topology -> (EP size, needs a backend knob)
    "ep4_1numa": (4, False),
    "ep4_4x1": (4, True),  # MEGAMOE_P2P_DOMAIN=self: 4x1 domains over GIN (p2p_split)
    "ep8_2numa": (8, True),
    "ep8_1domain": (8, False),  # MEGAMOE_P2P_DOMAIN=host: p2p_direct over the whole host
    "ep16_2x2numa": (16, True),
    "ep16_2x1domain": (16, True),
}
DEFAULT_TOPOLOGY: dict[int, str] = {4: "ep4_1numa", 8: "ep8_2numa", 16: "ep16_2x2numa"}
TOPOLOGY_DEFAULT_P2P_DOMAIN: dict[str, str] = {
    "ep4_4x1": "self",
    "ep8_1domain": "host",
    "ep16_2x1domain": "host",
}

P2P_SMS_110: tuple[tuple[int, int, int, int], ...] = (
    (72, 0, 0, 38),
    (64, 0, 0, 46),
    (80, 0, 0, 30),
    (56, 0, 0, 54),
)
HYBRID_SMS_110: tuple[tuple[int, int, int, int], ...] = (
    (56, 8, 8, 38),
    (48, 16, 16, 30),
    (64, 8, 8, 30),
)


def scale_sms(
    parts: Optional[Sequence[int]],
    num_sms: int,
    min_partition: int = 8,
    alignment: int = 8,
) -> Optional[tuple[int, ...]]:
    """Scale a 110-SM partition preset to ``num_sms`` (mirrors heuristic._scale_sm_partition)."""
    if parts is None:
        return None
    if num_sms == REFERENCE_SMS:
        return tuple(int(p) for p in parts)
    if len(parts) == 4 and parts[1] == 0 and parts[2] == 0:
        scaled = scale_sms((parts[0], parts[3]), num_sms, min_partition, alignment)
        assert scaled is not None
        return (scaled[0], 0, 0, scaled[1])
    floor = (min_partition + alignment - 1) // alignment * alignment
    head = [
        max(floor, int(num_sms * p / REFERENCE_SMS / alignment + 0.5) * alignment)
        for p in parts[:-1]
    ]
    rem = num_sms - sum(head)
    if rem < floor:
        return None
    return tuple(head + [rem])


def known_invalid(knobs: dict[str, Any], *, tokens: Optional[int] = None) -> bool:
    """Return True for knob combinations that hang or fail kernel validation."""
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

    # p2p_split with K2 tail reclaim off and K2 launch factor 2 hangs at first launch.
    if backend == "p2p_split" and k2_reclaim in ("off", False) and k2_lf == 2:
        return True
    # rank_local_combine is unsupported on hybrid or fused single-kernel decode.
    if rlc in ("on", True) and (backend == "hybrid" or fused in ("on", True)):
        return True
    # Two co-resident K2 CTAs per SM require 8-warp K2 with N <= 32 and M == 64.
    if k2_lf == 2:
        if k2_warps == 12 or (k2_n is not None and int(k2_n) > 32) or k2_m == 128:
            return True
    # K1 and K2 share k2_ready_queue workspace layout, so M must match when M=128 is used.
    if (k1_m == 128) != (k2_m == 128) and (k1_m is not None and k2_m is not None):
        return True
    # 12-warp dual-N8 K2 is only valid for M=64, N=16.
    if k2_warps == 12 and (k2_m == 128 or (k2_n is not None and int(k2_n) != 16)):
        return True
    # M=128 tiles are prefill-only (N in {64, 128}); M128xN128 fits at most 2 AB stages in SM120 SMEM.
    if k1_m == 128:
        if k1_n is not None and int(k1_n) not in (64, 128):
            return True
        if k1_n == 128 and k1_stages is not None and int(k1_stages) > 2:
            return True
        if knobs.get("k1_ctas_per_sm") == 2:
            return True
    if k2_m == 128:
        if k2_n is not None and int(k2_n) not in (64, 128):
            return True
        if k2_n == 128 and k2_stages is not None and int(k2_stages) > 2:
            return True
    # FC1 utility postprocess requires K1 M=64 and N in {16, 32}.
    if fc1_util in ("on", True):
        if k1_m == 128 or (k1_n is not None and int(k1_n) not in (16, 32)):
            return True
    # Fused single-kernel decode (B3) is only valid for small decode (T <= 16) and non-hybrid.
    if fused in ("on", True):
        if backend == "hybrid" or k1_m == 128 or k2_m == 128:
            return True
        if tokens is not None and tokens > 16:
            return True
    return False


def starting_presets(
    ep: int,
    tokens: int,
    split_max: int,
    hybrid: bool = False,
    backend_knob: Optional[bool] = None,
    num_sms: int = REFERENCE_SMS,
    min_partition: int = 8,
    alignment: int = 8,
    support_m128: bool = True,
) -> dict[str, dict[str, Any]]:
    """Named starting presets for standalone coordinate-descent tuning."""
    if backend_knob is None:
        backend_knob = ep >= 8
    split = backend_knob and (tokens <= split_max or not hybrid)
    backend = None if not backend_knob else ("p2p_split" if split else "hybrid")
    tuned: dict[str, Any] = {
        "backend": backend,
        "k1_n": 16,
        "k2_n": 32,
        "k2_warps": 8,
        "k1_ctas_per_sm": 2,
        "k2_launch_factor": 2,
        "k1_stages": 2,
        "weight_prefetch_ahead": 4,
        "fc1_utility_postprocess": "on",
        "weight_eviction_policy": "evict_first",
        "k2_tail_reclaim": "on",
        "dispatch_chunk_tokens": 32,
        "k2_ready_queue_bundle": 2,
    }
    out: dict[str, dict[str, Any]] = {"default": {"backend": backend}}
    if tokens < 512:
        out["decode_tuned"] = tuned
        if tokens <= 16 and backend == "p2p_split":
            out["decode_split_tuned"] = dict(tuned, fused_single_kernel="off")
    if tokens <= GENERIC_DECODE_MAX_TOKENS and backend != "hybrid":
        sms = scale_sms(GENERIC_DECODE_SMS, num_sms, min_partition, alignment)
        preset = dict(GENERIC_DECODE_KNOBS, backend=backend)
        if sms is not None:
            preset["sms"] = list(sms)
        out["generic_decode"] = preset
    if support_m128 and tokens >= 256 and backend != "hybrid":
        out["prefill_m128_n64_s3"] = {
            "backend": backend,
            "k1_m": 128,
            "k1_n": 64,
            "k2_m": 128,
            "k2_n": 64,
            "k1_stages": 3,
            "k2_stages": 3,
            "k2_warps": 8,
            "k2_ready_queue_bundle": 2,
        }
        if tokens >= 512:
            out["prefill_m128_n128_s2"] = {
                "backend": backend,
                "k1_m": 128,
                "k1_n": 128,
                "k2_m": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_warps": 8,
                "k2_ready_queue_bundle": 2,
            }
    return out


def coordinate_dimensions(
    ep: int,
    tokens: int,
    backend: Optional[str],
    split_max: int,
    num_sms: int = REFERENCE_SMS,
    hybrid: bool = False,
    extra_sms: Iterable[Sequence[int]] = (),
    *,
    min_partition: int = 8,
    alignment: int = 8,
    support_m128: bool = True,
) -> list[tuple[str, list[Any]]]:
    """Coordinate-descent knob axes for standalone ``tune_table.py``."""
    dims: list[tuple[str, list[Any]]] = []
    if ep == 8 and hybrid and backend is not None:
        dims.append(("backend", ["p2p_split", "hybrid"] if tokens <= split_max else ["hybrid"]))
    if support_m128 and tokens >= 256 and backend != "hybrid":
        dims.append(("k1_m", [64, 128]))
    k1_n_vals = [16, 32] + ([64] if tokens >= 128 else []) + ([128] if tokens >= 256 else [])
    dims.append(("k1_n", k1_n_vals))
    if support_m128 and tokens >= 256 and backend != "hybrid":
        dims.append(("k2_m", [64, 128]))
    k2_n_vals = [16, 32] + ([64] if tokens >= 128 else []) + ([128] if tokens >= 256 else [])
    dims.append(("k2_n", k2_n_vals))
    dims += [
        ("k2_warps", [8, 12]),
        ("k1_ctas_per_sm", [1, 2]),
        ("k2_launch_factor", [1, 2]),
    ]
    if backend != "hybrid" and tokens <= 128:
        dims.append(("push_dispatch", ["off"] if tokens <= 64 else ["on"]))
        dims.append(("k1_t0_prefetch", [0 if tokens <= 64 else 64]))
    dims += [
        ("weight_prefetch_ahead", [0, 4, 8]),
        ("k1_stages", [None, 2, 3]),
        ("k2_stages", [None, 2, 3]),
    ]
    if tokens <= 128:
        dims.append(("k2_ready_queue_bundle", [1, 2]))
    else:
        dims.append(("k2_ready_queue_bundle", [2, 4, 8]))
    base_sms = P2P_SMS_110 if backend != "hybrid" else HYBRID_SMS_110
    sms_choices: list[Any] = [None]
    seen_sms: set[tuple[int, ...]] = set()
    for p in base_sms:
        scaled = scale_sms(p, num_sms, min_partition, alignment)
        if scaled is not None and scaled not in seen_sms:
            seen_sms.add(scaled)
            sms_choices.append(scaled)
    for p in extra_sms:
        tp = tuple(int(v) for v in p)
        if tp not in seen_sms:
            seen_sms.add(tp)
            sms_choices.append(tp)
    dims += [
        ("sms", sms_choices),
        ("k2_tail_reclaim", ["on", "off"]),
        ("fc1_utility_postprocess", ["on", "off"]),
        ("weight_eviction_policy", ["evict_first", "default"]),
        ("activation_eviction_policy", ["evict_last", "default"]),
    ]
    if backend != "hybrid":
        if backend != "p2p_split" or tokens >= 512:
            dims.append(("rank_local_combine", ["on", "off"]))
    if tokens >= 512 and backend != "hybrid":
        dims.append(("dispatch_warps", [1, 2, 4]))
    if backend == "p2p_split":
        if tokens <= 16:
            dims.append(("fused_single_kernel", ["on", "off"]))
        if tokens <= 512:
            dims.append(("xnuma_chunks", [0, 2, 4, 8]))
        if ep >= 16:
            dims.append(("xnuma_pack", ["on", "off"]))
    return dims


def table_knobs_to_shim_knobs(
    knobs: dict[str, Any],
    *,
    allowed_fields: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Translate ``tuned_table.json`` knob names to FlashInfer shim ``config.knobs``."""
    out: dict[str, Any] = {}
    backend = knobs.get("backend") or knobs.get("comm_backend")
    if backend in ("p2p_direct", "p2p_split"):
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
        "dispatch_chunk_tokens",
        "k1_t0_prefetch",
    ):
        if knobs.get(key) is not None:
            out[key] = int(knobs[key])
    bundle = knobs.get("ready_queue_bundle", knobs.get("k2_ready_queue_bundle"))
    if bundle is not None:
        out["ready_queue_bundle"] = int(bundle)
    for key in (
        "k2_tail_reclaim",
        "fc1_utility_postprocess",
        "push_dispatch",
        "rank_local_combine",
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
    """Translate FlashInfer shim ``config.knobs`` back to ``tuned_table.json`` format."""
    out: dict[str, Any] = {}
    if include_backend and knobs.get("comm_backend") is not None:
        out["backend"] = str(knobs["comm_backend"])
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
        "dispatch_chunk_tokens",
        "k1_t0_prefetch",
    ):
        if knobs.get(key) is not None:
            out[key] = int(knobs[key])
    if knobs.get("ready_queue_bundle") is not None:
        out["k2_ready_queue_bundle"] = int(knobs["ready_queue_bundle"])
    for key in (
        "k2_tail_reclaim",
        "fc1_utility_postprocess",
        "push_dispatch",
        "rank_local_combine",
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
    support_m128: bool = False,
    allowed_fields: Optional[set[str]] = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate compact, legal ``(name, shim_knobs)`` candidates for FlashInfer offline tuning.

    Always starts with ``("default", {})`` (the built-in tuned_table / heuristic
    baseline) so the tuner can compare every candidate against the shipped rule.
    """
    is_split = n_cross > 0
    backend = "p2p_split" if is_split else "p2p_direct"
    base_backend: dict[str, Any] = {"backend": backend} if is_split else {}

    sms_80 = scale_sms((80, 0, 0, 30), num_sms, sm_min_partition, sm_partition_alignment)
    sms_72 = scale_sms((72, 0, 0, 38), num_sms, sm_min_partition, sm_partition_alignment)
    sms_64 = scale_sms((64, 0, 0, 46), num_sms, sm_min_partition, sm_partition_alignment)

    raw: list[tuple[str, dict[str, Any]]] = [("default", {})]

    if tokens <= 256:
        # Decode regime: N16/N32 tiles, residency doubling, L2 eviction & prefetch, B3 fused.
        if is_split and tokens <= 16:
            raw.append(("fused_b3_on", {**base_backend, "fused_single_kernel": "on"}))
            raw.append(("fused_b3_off", {**base_backend, "fused_single_kernel": "off"}))
        raw.append((
            "decode_generic_80_30",
            {
                **base_backend,
                **GENERIC_DECODE_KNOBS,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n16_n32_dual",
            {
                **base_backend,
                "k1_n": 16,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_ctas_per_sm": 2,
                "k2_launch_factor": 2,
                "k1_stages": 2,
                "weight_prefetch_ahead": 4,
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n16_n16_s3",
            {
                **base_backend,
                "k1_n": 16,
                "k2_n": 16,
                "k2_warps": 8,
                "k1_stages": 3,
                "k2_stages": 3,
                "k1_ctas_per_sm": 2,
                "k2_launch_factor": 2,
                "weight_prefetch_ahead": 4,
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 1,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n32_n32_s3_72_38",
            {
                **base_backend,
                "k1_n": 32,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_stages": 3,
                "k2_stages": 3,
                "k1_ctas_per_sm": 1,
                "k2_launch_factor": 1,
                "weight_prefetch_ahead": 4,
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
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
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_64)} if sms_64 else {}),
            },
        ))
        if not is_split:
            raw.append((
                "decode_n32_rlc_on",
                {
                    "k1_n": 32,
                    "k2_n": 32,
                    "k2_warps": 8,
                    "k1_stages": 3,
                    "weight_eviction_policy": "evict_first",
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
        if tokens >= 64:
            raw.append((
                "decode_n32_n64_s2",
                {
                    **base_backend,
                    "k1_n": 32,
                    "k2_n": 64,
                    "k2_warps": 8,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "weight_prefetch_ahead": 4,
                    "weight_eviction_policy": "evict_first",
                    "k2_tail_reclaim": "on",
                    "k2_ready_queue_bundle": 2,
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))
    else:
        # Prefill regime (T > 256): N64/N128 tiles, optional M128 tiles, SM splits, bundle sizes.
        raw.append((
            "prefill_m64_n64_s3_72_38",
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
            "prefill_m64_n64_s2_w12",
            {
                **base_backend,
                "k1_n": 64,
                "k2_n": 64,
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_warps": 12,
                "k2_ready_queue_bundle": 4,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_64)} if sms_64 else {}),
            },
        ))
        raw.append((
            "prefill_m64_n128_s2_72_38",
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
            "prefill_m64_n128_s2_80_30",
            {
                **base_backend,
                "k1_n": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_warps": 8,
                "k2_ready_queue_bundle": 2,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "prefill_m64_n128_s2_evict",
            {
                **base_backend,
                "k1_n": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_warps": 8,
                "weight_prefetch_ahead": 4,
                "weight_eviction_policy": "evict_first",
                "k2_ready_queue_bundle": 4,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_72)} if sms_72 else {}),
            },
        ))
        if support_m128:
            raw.append((
                "prefill_m128_n64_s3_72_38",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 64,
                    "k2_m": 128,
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
                "prefill_m128_n128_s2_72_38",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 128,
                    "k2_m": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 2,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))
            raw.append((
                "prefill_m128_n128_s2_64_46",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 128,
                    "k2_m": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_64)} if sms_64 else {}),
                },
            ))
        if not is_split:
            raw.append((
                "prefill_m64_n128_rlc_on",
                {
                    "k1_n": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))

    # Deduplicate after converting to shim knobs and dropping any invalid combos.
    out: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[tuple[str, Any], ...]] = set()
    for name, table_knobs in raw:
        if table_knobs and known_invalid(table_knobs, tokens=tokens):
            continue
        shim = table_knobs_to_shim_knobs(table_knobs, allowed_fields=allowed_fields)
        key = tuple(sorted(shim.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append((name, shim))
    return out



def table_knobs_to_shim_knobs(
    knobs: dict[str, Any],
    *,
    allowed_fields: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Translate ``tuned_table.json`` knob names to FlashInfer shim ``config.knobs``."""
    out: dict[str, Any] = {}
    backend = knobs.get("backend") or knobs.get("comm_backend")
    if backend in ("p2p_direct", "p2p_split"):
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
        "dispatch_chunk_tokens",
        "k1_t0_prefetch",
    ):
        if knobs.get(key) is not None:
            out[key] = int(knobs[key])
    bundle = knobs.get("ready_queue_bundle", knobs.get("k2_ready_queue_bundle"))
    if bundle is not None:
        out["ready_queue_bundle"] = int(bundle)
    for key in (
        "k2_tail_reclaim",
        "fc1_utility_postprocess",
        "push_dispatch",
        "rank_local_combine",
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
    """Translate FlashInfer shim ``config.knobs`` back to ``tuned_table.json`` format."""
    out: dict[str, Any] = {}
    if include_backend and knobs.get("comm_backend") is not None:
        out["backend"] = str(knobs["comm_backend"])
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
        "dispatch_chunk_tokens",
        "k1_t0_prefetch",
    ):
        if knobs.get(key) is not None:
            out[key] = int(knobs[key])
    if knobs.get("ready_queue_bundle") is not None:
        out["k2_ready_queue_bundle"] = int(knobs["ready_queue_bundle"])
    for key in (
        "k2_tail_reclaim",
        "fc1_utility_postprocess",
        "push_dispatch",
        "rank_local_combine",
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
    support_m128: bool = False,
    allowed_fields: Optional[set[str]] = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate compact, legal ``(name, shim_knobs)`` candidates for FlashInfer offline tuning.

    Always starts with ``("default", {})`` (the built-in tuned_table / heuristic
    baseline) so the tuner can compare every candidate against the shipped rule.
    """
    is_split = n_cross > 0
    backend = "p2p_split" if is_split else "p2p_direct"
    base_backend: dict[str, Any] = {"backend": backend} if is_split else {}

    sms_80 = scale_sms((80, 0, 0, 30), num_sms, sm_min_partition, sm_partition_alignment)
    sms_72 = scale_sms((72, 0, 0, 38), num_sms, sm_min_partition, sm_partition_alignment)
    sms_64 = scale_sms((64, 0, 0, 46), num_sms, sm_min_partition, sm_partition_alignment)

    raw: list[tuple[str, dict[str, Any]]] = [("default", {})]

    if tokens <= 256:
        # Decode regime: N16/N32 tiles, residency doubling, L2 eviction & prefetch, B3 fused.
        if is_split and tokens <= 16:
            raw.append(("fused_b3_on", {**base_backend, "fused_single_kernel": "on"}))
            raw.append(("fused_b3_off", {**base_backend, "fused_single_kernel": "off"}))
        raw.append((
            "decode_generic_80_30",
            {
                **base_backend,
                **GENERIC_DECODE_KNOBS,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n16_n32_dual",
            {
                **base_backend,
                "k1_n": 16,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_ctas_per_sm": 2,
                "k2_launch_factor": 2,
                "k1_stages": 2,
                "weight_prefetch_ahead": 4,
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n16_n16_s3",
            {
                **base_backend,
                "k1_n": 16,
                "k2_n": 16,
                "k2_warps": 8,
                "k1_stages": 3,
                "k2_stages": 3,
                "k1_ctas_per_sm": 2,
                "k2_launch_factor": 2,
                "weight_prefetch_ahead": 4,
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 1,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n32_n32_s3_80_30",
            {
                **base_backend,
                "k1_n": 32,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_stages": 3,
                "k2_stages": 3,
                "k1_ctas_per_sm": 1,
                "k2_launch_factor": 1,
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "decode_n32_n32_s3_72_38",
            {
                **base_backend,
                "k1_n": 32,
                "k2_n": 32,
                "k2_warps": 8,
                "k1_stages": 3,
                "k2_stages": 3,
                "k1_ctas_per_sm": 1,
                "k2_launch_factor": 1,
                "weight_prefetch_ahead": 4,
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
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
                "fc1_utility_postprocess": "on",
                "weight_eviction_policy": "evict_first",
                "k2_tail_reclaim": "on",
                "k2_ready_queue_bundle": 2,
                **({"sms": list(sms_64)} if sms_64 else {}),
            },
        ))
        if not is_split:
            raw.append((
                "decode_n32_rlc_on",
                {
                    "k1_n": 32,
                    "k2_n": 32,
                    "k2_warps": 8,
                    "k1_stages": 3,
                    "weight_eviction_policy": "evict_first",
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
        if tokens >= 64:
            raw.append((
                "decode_n32_n64_s2",
                {
                    **base_backend,
                    "k1_n": 32,
                    "k2_n": 64,
                    "k2_warps": 8,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "weight_prefetch_ahead": 4,
                    "weight_eviction_policy": "evict_first",
                    "k2_tail_reclaim": "on",
                    "k2_ready_queue_bundle": 2,
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))
    else:
        # Prefill regime (T > 256): N64/N128 tiles, optional M128 tiles, SM splits, bundle sizes.
        raw.append((
            "prefill_m64_n64_s3_72_38",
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
            "prefill_m64_n64_s2_w12",
            {
                **base_backend,
                "k1_n": 64,
                "k2_n": 64,
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_warps": 12,
                "k2_ready_queue_bundle": 4,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_64)} if sms_64 else {}),
            },
        ))
        raw.append((
            "prefill_m64_n128_s2_72_38",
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
            "prefill_m64_n128_s2_80_30",
            {
                **base_backend,
                "k1_n": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_warps": 8,
                "k2_ready_queue_bundle": 2,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_80)} if sms_80 else {}),
            },
        ))
        raw.append((
            "prefill_m64_n128_s2_evict",
            {
                **base_backend,
                "k1_n": 128,
                "k2_n": 128,
                "k1_stages": 2,
                "k2_stages": 2,
                "k2_warps": 8,
                "weight_prefetch_ahead": 4,
                "weight_eviction_policy": "evict_first",
                "k2_ready_queue_bundle": 4,
                "k2_tail_reclaim": "on",
                **({"sms": list(sms_72)} if sms_72 else {}),
            },
        ))
        if support_m128:
            raw.append((
                "prefill_m128_k1n128_k2n64_s2_80_30_rlc",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 128,
                    "k2_m": 128,
                    "k2_n": 64,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 2,
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    "weight_eviction_policy": "evict_first",
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
            raw.append((
                "prefill_m128_k1n128_k2n64_s2_80_30",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 128,
                    "k2_m": 128,
                    "k2_n": 64,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 2,
                    "k2_tail_reclaim": "on",
                    "weight_eviction_policy": "evict_first",
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
            raw.append((
                "prefill_m128_n128_s2_80_30_rlc",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 128,
                    "k2_m": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    "weight_eviction_policy": "evict_first",
                    **({"sms": list(sms_80)} if sms_80 else {}),
                },
            ))
            raw.append((
                "prefill_m128_n64_s3_72_38",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 64,
                    "k2_m": 128,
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
                "prefill_m128_n128_s2_72_38",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 128,
                    "k2_m": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 2,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))
            raw.append((
                "prefill_m128_n128_s2_64_46",
                {
                    **base_backend,
                    "k1_m": 128,
                    "k1_n": 128,
                    "k2_m": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    **({"sms": list(sms_64)} if sms_64 else {}),
                },
            ))
        if not is_split:
            raw.append((
                "prefill_m64_n128_rlc_on",
                {
                    "k1_n": 128,
                    "k2_n": 128,
                    "k1_stages": 2,
                    "k2_stages": 2,
                    "k2_warps": 8,
                    "k2_ready_queue_bundle": 4,
                    "k2_tail_reclaim": "on",
                    "rank_local_combine": "on",
                    **({"sms": list(sms_72)} if sms_72 else {}),
                },
            ))

    # Deduplicate after converting to shim knobs and dropping any invalid combos.
    out: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[tuple[str, Any], ...]] = set()
    for name, table_knobs in raw:
        if table_knobs and known_invalid(table_knobs, tokens=tokens):
            continue
        shim = table_knobs_to_shim_knobs(table_knobs, allowed_fields=allowed_fields)
        key = tuple(sorted(shim.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append((name, shim))
    return out


__all__ = [
    "DEFAULT_TOPOLOGY",
    "GENERIC_DECODE_KNOBS",
    "GENERIC_DECODE_MAX_TOKENS",
    "GENERIC_DECODE_SMS",
    "HYBRID_SMS_110",
    "P2P_SMS_110",
    "REFERENCE_SMS",
    "TOPOLOGIES",
    "TOPOLOGY_DEFAULT_P2P_DOMAIN",
    "coordinate_dimensions",
    "flashinfer_candidates",
    "known_invalid",
    "scale_sms",
    "shim_knobs_to_table_knobs",
    "starting_presets",
    "table_knobs_to_shim_knobs",
]
