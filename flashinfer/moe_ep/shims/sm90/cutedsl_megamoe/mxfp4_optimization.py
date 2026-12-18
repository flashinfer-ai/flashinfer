# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Candidate generation and strategy validation for fused Hopper MXFP4."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
from typing import Any

from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.mxfp4_policy import (
    MXFP4_OPTIMIZATION_VERSION,
    Mxfp4Optimizations,
    resolve_mxfp4_optimizations,
    validate_mxfp4_optional_optimizations,
)
from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_tuner import (
    MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE,
    MXFP4_TUNING_TOKEN_BUCKETS,
    hopper_mxfp4_default_tactic,
    normalize_hopper_mxfp4_routing_profile,
    _ordered_base_candidates,
    _tactic,
    validate_hopper_mxfp4_tactic,
)
from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.tuner import validate_dispatch_pull


MXFP4_STRATEGY_FIELDS = frozenset({"fc2_tail_n8", "fc1_ready_mode", "tail_split_pairs"})


# Pull-buffer tactic fields: the compact (one slot per active warp) buffer,
# rows in flight per active dispatch warp, and the per-pass rotation of the
# warp -> row assignment.  A normalized tactic carries them only when they
# differ from these defaults, so tactics, candidate sets and cache entries that
# do not use them keep their identity.  Applying a tactic resets omitted fields
# to the defaults.  ``fc2_row_store`` travels the same way and is on by default:
# a tactic carries ``fc2_row_store: False`` to keep the per-token-group stores.
MXFP4_PULL_DEFAULTS: dict[str, Any] = {
    "compact_pull_buffer": False,
    "dispatch_pull_batch": 1,
    "dispatch_pull_rotate": False,
    "fc2_row_store": True,
    # Decode forms of the megakernel (same output bytes; TUNING.md). A kernel
    # layout that cannot take one is built without it.
    #   CTA 0 alone prepares the dispatch and runs the first NVLink barrier.
    "solo_dispatch_preamble": False,
    #   Every CTA but CTA 0 returns after its roles.
    "early_cta_exit": False,
    #   (math, producers, dispatch) registers per thread of the unfolded
    #   swap-AB layout; None = the fitted warpgroup plan.
    "warpgroup_reg_budget": None,
    #   Load the next K128 stage while the current WGMMAs run (N64 / N72 /
    #   N80 tiles).
    "k128_mainloop_prefetch": True,
    #   Skip FC1 store chunks of a task without a valid token.
    "skip_empty_epilogue": False,
    #   -1 = the serial pull's row choose unrolled; 0 = one run-time loop.
    "dispatch_choose_unroll": -1,
    #   The live count push of CTA 0 as one run-time loop.
    "dispatch_count_loop": False,
    #   A task whose valid tokens fit 8 or 16 runs FC1 and FC2 with that
    #   WGMMA token width (MXFP4, tile 256x32x128).
    "tail_width_select": False,
    #   The send-count atomics of the dispatch preparation back to back.
    "dispatch_count_exchange": False,
}
_BOOL_FIELDS = (
    "compact_pull_buffer",
    "fc2_row_store",
    "solo_dispatch_preamble",
    "early_cta_exit",
    "k128_mainloop_prefetch",
    "skip_empty_epilogue",
    "dispatch_count_loop",
    "tail_width_select",
    "dispatch_count_exchange",
)


def _normalize_pull_fields(
    tactic: Mapping[str, Any], core: Mapping[str, Any]
) -> dict[str, Any]:
    selected = {
        name: tactic.get(name, default) for name, default in MXFP4_PULL_DEFAULTS.items()
    }
    for name in _BOOL_FIELDS:
        if type(selected[name]) is not bool:
            raise ValueError(f"{name} must be a bool")
    validate_dispatch_pull(
        compact_pull_buffer=selected["compact_pull_buffer"],
        dispatch_pull_batch=selected["dispatch_pull_batch"],
        dispatch_pull_rotate=selected["dispatch_pull_rotate"],
        token_back_mode=core["token_back_mode"],
        dedup_dispatch=core["dedup_dispatch"],
        grouped_token_back=core["grouped_token_back"],
        active_dispatch_warps=core["active_dispatch_warps"],
    )
    budget = selected["warpgroup_reg_budget"]
    if budget is not None:
        if (
            not isinstance(budget, (tuple, list))
            or len(budget) != 3
            or any(type(v) is not int or v % 8 for v in budget)
            or not 128 <= budget[0] <= 256
            or not (24 <= budget[1] <= 128 and 24 <= budget[2] <= 128)
            or 8 * budget[0] + 4 * budget[1] + 4 * budget[2] > 2048
        ):
            raise ValueError(
                "warpgroup_reg_budget must be (math, producers, dispatch) "
                "registers in multiples of 8: math 128..256, producers and "
                "dispatch 24..128, 8 * math + 4 * producers + 4 * dispatch "
                "<= 2048"
            )
        selected["warpgroup_reg_budget"] = tuple(budget)
    if selected["dispatch_choose_unroll"] not in (-1, 0) or (
        type(selected["dispatch_choose_unroll"]) is not int
    ):
        raise ValueError("dispatch_choose_unroll must be -1 or 0")
    return {
        name: value
        for name, value in selected.items()
        if value != MXFP4_PULL_DEFAULTS[name]
    }


def normalize_mxfp4_optimization_tactic(
    tactic: Mapping[str, Any],
) -> dict[str, Any]:
    """Expand a complete legacy tactic or validate a complete strategy tactic.

    Legacy 17/19-field tactics keep tail-pair scheduling off. Partial FC2-tail
    and readiness identities are rejected. Returning every strategy field makes
    an old tactic reset the protocol instead of retaining a previous setting.
    """
    if not isinstance(tactic, Mapping):
        raise TypeError("MXFP4 tactic must be a mapping")
    pull_fields = {k: v for k, v in tactic.items() if k in MXFP4_PULL_DEFAULTS}
    tactic = {k: v for k, v in tactic.items() if k not in MXFP4_PULL_DEFAULTS}
    legacy_strategy_fields = MXFP4_STRATEGY_FIELDS - {"tail_split_pairs"}
    present = legacy_strategy_fields.intersection(tactic)
    if present and present != legacy_strategy_fields:
        raise ValueError(
            "MXFP4 strategy tactic requires both fc2_tail_n8 and fc1_ready_mode"
        )
    core = validate_hopper_mxfp4_tactic(
        {
            key: value
            for key, value in tactic.items()
            if key not in MXFP4_STRATEGY_FIELDS
        },
    )
    tail = tactic.get("fc2_tail_n8", False)
    ready = tactic.get("fc1_ready_mode", "tile")
    validate_mxfp4_optional_optimizations(fc2_tail_n8=tail, fc1_ready_mode=ready)
    tail_pairs = tactic.get("tail_split_pairs", False)
    if type(tail_pairs) is not bool:
        raise ValueError("tail_split_pairs must be a bool")
    if tail_pairs:
        if core["cluster_shape_mnk"] != (1, 2, 1):
            raise ValueError(
                "MXFP4 tail_split_pairs requires cluster_shape_mnk=(1, 2, 1)"
            )
        if ready != "tile":
            raise ValueError("MXFP4 tail_split_pairs requires fc1_ready_mode='tile'")
    return dict(
        core,
        fc2_tail_n8=tail,
        fc1_ready_mode=ready,
        tail_split_pairs=tail_pairs,
        **_normalize_pull_fields(pull_fields, core),
    )


def resolve_mxfp4_tactic_optimizations(
    tactic: Mapping[str, Any],
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
    local_optimizations: bool = True,
    skip_zero_counts: bool = True,
) -> Mxfp4Optimizations:
    """Check model/protocol eligibility before allocating a fused workspace."""
    for name, value in (
        ("hidden", hidden),
        ("intermediate", intermediate),
        ("num_experts", num_experts),
        ("world_size", world_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if num_experts % world_size:
        raise ValueError("num_experts must be divisible by world_size")
    selected = normalize_mxfp4_optimization_tactic(tactic)
    tile = selected["mma_tiler_mnk"]
    if hidden % tile[2] or intermediate % tile[2]:
        raise ValueError("MXFP4 tile K must divide hidden and intermediate")
    # Match the existing fused constructor's effective normalization: folded
    # producers force direct FC1 stores and early publication. This affects
    # protocol eligibility, not the requested tactic recorded by the caller.
    folded = selected["fold_producer_warps"] and selected["active_dispatch_warps"] == 1
    return resolve_mxfp4_optimizations(
        fp8_scale_mode="mxfp4_hybrid",
        mma_tiler_mnk=tile,
        cluster_shape_mnk=selected["cluster_shape_mnk"],
        static_expert_shape=(num_experts // world_size, intermediate * 2, hidden),
        world_size=world_size,
        pingpong=selected["pingpong"],
        token_back_by_dispatch=selected["token_back_mode"] != "epi_warps",
        fc2_in_kernel_topk_reduce=selected["in_kernel_fc2_reduce"],
        fc1_early_done_publish=folded or selected["fc1_early_done_publish"],
        fc1_store_offload=False if folded else selected["fc1_store_offload"],
        fc2_tail_n8=selected["fc2_tail_n8"],
        fc1_ready_mode=selected["fc1_ready_mode"],
        local_optimizations=local_optimizations,
        skip_zero_counts=skip_zero_counts,
    )


def expand_mxfp4_optimization_candidates(
    tactics: Iterable[Mapping[str, Any]],
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
) -> list[dict[str, Any]]:
    """Keep base candidates first, then add at most three eligible variants.

    No new tile, layout or total-token rule is introduced. Ineligible optional
    variants are omitted, while invalid base candidates remain explicit errors.
    This is a bounded strategy union for live measurement, not a winner table.
    """
    base = []
    for tactic in tactics:
        normalized = normalize_mxfp4_optimization_tactic(tactic)
        resolve_mxfp4_tactic_optimizations(
            normalized,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_experts,
            world_size=world_size,
        )
        if normalized not in base:
            base.append(normalized)
    result = list(base)
    for tactic in base:
        for tail, ready in ((True, "tile"), (False, "k256"), (True, "k256")):
            candidate = dict(tactic, fc2_tail_n8=tail, fc1_ready_mode=ready)
            try:
                resolve_mxfp4_tactic_optimizations(
                    candidate,
                    hidden=hidden,
                    intermediate=intermediate,
                    num_experts=num_experts,
                    world_size=world_size,
                )
            except ValueError:
                continue
            if candidate not in result:
                result.append(candidate)
    return result


def _tail_pair_candidate_extensions() -> list[dict[str, Any]]:
    """Retain measured large-token anchors and one tail neighbor per anchor.

    The eight frozen block-permutation winners supply the small-token seeds.
    Four measured large-token strategies reuse the same M256N64K256 layout.
    These are candidates for live measurement, not new heuristic winners.
    """
    seeds = [
        normalize_mxfp4_optimization_tactic(hopper_mxfp4_default_tactic(token))
        for token in MXFP4_TUNING_TOKEN_BUCKETS
    ]
    large = [
        dict(seeds[-1], group_hint=group, fc2_tail_n8=True, fc1_ready_mode=ready)
        for group, ready in (
            (528, "tile"),
            (256, "k256"),
            (512, "k256"),
            (128, "k256"),
        )
    ]
    # Whole-tile readiness is required by independent expert-tail scheduling.
    # Keep N8 where already selected: it is compatible with this task mapping.
    tails = [
        dict(
            tactic,
            cluster_shape_mnk=(1, 2, 1),
            fc1_ready_mode="tile",
            tail_split_pairs=True,
        )
        for tactic in (*seeds, *large)
    ]
    return [*large, *tails]


def mxfp4_tail_candidate_provenance() -> dict[str, Any]:
    """Bind per-candidate eligibility and exact added strategies into the cache."""
    return {
        "eligibility": "per_candidate_v1",
        "candidate_union_sha256": mxfp4_optimization_candidate_sha256(
            _tail_pair_candidate_extensions()
        ),
    }


# The FP8 heuristic's buckets: 8, 16, ..., 32768 tokens per rank.
MXFP4_FUSED_DEFAULT_TOKEN_BUCKETS = tuple(1 << power for power in range(3, 16))


def _strategy(
    core: Mapping[str, Any],
    *,
    n8: bool = False,
    ready: str = "tile",
    tail_pairs: bool = False,
    compact: bool = False,
    batch: int = 1,
    rotate: bool = False,
    **fields: Any,
) -> dict[str, Any]:
    return normalize_mxfp4_optimization_tactic(
        dict(
            core,
            fc2_tail_n8=n8,
            fc1_ready_mode=ready,
            tail_split_pairs=tail_pairs,
            compact_pull_buffer=compact,
            dispatch_pull_batch=batch,
            dispatch_pull_rotate=rotate,
            **fields,
        )
    )


def _folded_n64(tile_k: int, group_hint: int, stages: int, cluster=(1, 1, 1)):
    return _tactic(
        (256, 64, tile_k),
        group_hint=group_hint,
        stages=stages,
        cluster=cluster,
        active_dispatch_warps=1,
        fc1_early_done_publish=True,
        fold_producer_warps=True,
    )


def _k256_fused_defaults() -> dict[int, dict[str, Any]]:
    # H7168/I3072/E384/top-6/EP4. T8 and T32 keep the legacy winners and T16
    # takes a base candidate; the rest add compact pull buffers, K256 FC1
    # readiness, FC2 N8 tails, tail pairs and rotation where they measured faster.
    n16 = dict(load_balance="static", fc1_store_offload=True)
    t8 = _strategy(_tactic((256, 16, 256), group_hint=132, stages=1, **n16))
    t16 = _strategy(_tactic((256, 16, 256), group_hint=512, stages=2))
    t32 = _strategy(_tactic((256, 16, 256), group_hint=132, stages=1, **n16))
    t64 = _strategy(
        _tactic(
            (256, 16, 256),
            group_hint=330,
            stages=1,
            cluster=(1, 1, 1),
            fc1_store_offload=True,
        )
    )
    t256 = _strategy(
        _tactic(
            (256, 32, 256),
            group_hint=330,
            stages=2,
            cluster=(1, 1, 1),
            active_dispatch_warps=2,
            fc1_store_offload=True,
        ),
        compact=True,
        # Measured without the FC2 row store, which this tile admits.
        fc2_row_store=False,
    )
    t512 = _strategy(
        _folded_n64(256, 512, 1, cluster=(2, 1, 1)), ready="k256", compact=True
    )
    t1024 = _strategy(
        _folded_n64(256, 528, 1, cluster=(2, 1, 1)),
        n8=True,
        ready="k256",
        compact=True,
    )
    t4096 = _strategy(
        _folded_n64(256, 528, 1, cluster=(1, 2, 1)),
        n8=True,
        tail_pairs=True,
        compact=True,
    )
    t32768 = _strategy(
        _folded_n64(256, 330, 1, cluster=(1, 2, 1)),
        tail_pairs=True,
        compact=True,
        rotate=True,
    )
    return {
        8: t8,
        16: t16,
        32: t32,
        64: t64,
        128: t64,
        256: t256,
        512: t512,
        1024: t1024,
        2048: t1024,
        4096: t4096,
        8192: t4096,
        16384: t4096,
        32768: t32768,
    }


def _k128_fused_defaults() -> dict[int, dict[str, Any]]:
    # H2560/I640/E512/top-10/EP2: unfolded N16 up to T256, N32 at T512, then
    # folded N64 with batched, rotated dispatch pulls.
    def unfolded(tile_n, group_hint, stages, warps, load_balance="atomic_counter"):
        return _strategy(
            _tactic(
                (256, tile_n, 128),
                group_hint=group_hint,
                stages=stages,
                cluster=(1, 1, 1),
                load_balance=load_balance,
                active_dispatch_warps=warps,
                fc1_store_offload=True,
            )
        )

    t8 = unfolded(16, 132, 1, 2, "static")
    t16 = unfolded(16, 330, 2, 2)
    t32 = unfolded(16, 330, 2, 4)
    t64 = unfolded(16, 330, 2, 4, "static")
    t512 = unfolded(32, 330, 2, 4)
    t1024 = _strategy(_folded_n64(128, 264, 1), batch=2, rotate=True)
    t4096 = _strategy(_folded_n64(128, 330, 3), batch=3, rotate=True)
    t8192 = _strategy(_folded_n64(128, 264, 3), batch=3, rotate=True)
    t32768 = _strategy(_folded_n64(128, 330, 1), batch=3, rotate=True)
    return {
        8: t8,
        16: t16,
        32: t32,
        64: t64,
        128: t16,
        256: t32,
        512: t512,
        1024: t1024,
        2048: t1024,
        4096: t4096,
        8192: t8192,
        16384: t8192,
        32768: t32768,
    }


_ONE_GROUP = 1 << 20
_REG_BUDGET = (184, 96, 48)


def _decode(tile, *, loops=True, **options) -> dict[str, Any]:
    """An unfolded store-server tactic; ``loops`` = both dispatch loop fields."""
    core = {
        name: options.pop(name)
        for name in (
            "cluster",
            "load_balance",
            "active_dispatch_warps",
            "dedup_dispatch",
        )
        if name in options
    }
    if loops:
        options.update(dispatch_choose_unroll=0, dispatch_count_loop=True)
    return _strategy(
        _tactic(
            tile,
            group_hint=options.pop("group_hint", _ONE_GROUP),
            stages=1,
            fc1_store_offload=True,
            **{"cluster": (1, 1, 1), **core},
        ),
        **options,
    )


def _folded(tile_n, group_hint, stages=1, cluster=(2, 1, 1), **fields):
    return _strategy(
        dict(
            _folded_n64(256, group_hint, stages, cluster=cluster),
            mma_tiler_mnk=(256, tile_n, 256),
        ),
        **fields,
    )


# 8-rank defaults selected in H200 serving runs in November 2026, keyed by
# the workspace capacities they ran at. The DeepSeek-V4-Pro 512 entry takes
# the compact pull buffer from kernel timing in December 2026.
def _qwen_ep8_defaults() -> dict[int, dict[str, Any]]:
    overlap = dict(solo_dispatch_preamble=True, early_cta_exit=True)
    n64 = dict(loops=False, warpgroup_reg_budget=_REG_BUDGET)
    return {
        32: _decode((256, 16, 128), group_hint=330, **overlap),
        48: _decode((256, 16, 128), warpgroup_reg_budget=_REG_BUDGET),
        160: _decode(
            (256, 32, 128),
            warpgroup_reg_budget=_REG_BUDGET,
            skip_empty_epilogue=True,
            tail_width_select=True,
        ),
        256: _decode((256, 64, 128), **n64),
        1024: _decode((256, 64, 128), **n64),
        8192: _decode(
            (256, 64, 128), dedup_dispatch=True, k128_mainloop_prefetch=False, **n64
        ),
    }


def _pro_ep8_defaults() -> dict[int, dict[str, Any]]:
    one_warp = dict(active_dispatch_warps=1, early_cta_exit=True)
    return {
        1: _decode(
            (256, 16, 256),
            group_hint=132,
            cluster=(2, 1, 1),
            load_balance="static",
            solo_dispatch_preamble=True,
            **one_warp,
        ),
        64: _decode((256, 16, 256), dispatch_count_exchange=True, **one_warp),
        512: _folded(80, 512, compact=True),
    }


def _flash_ep8_defaults() -> dict[int, dict[str, Any]]:
    overlap = dict(solo_dispatch_preamble=True, early_cta_exit=True)
    t16 = _decode((256, 16, 256), **overlap)
    return {
        8: _decode((256, 16, 256), cluster=(2, 1, 1), load_balance="static", **overlap),
        16: t16,
        32: t16,
        48: _decode((256, 32, 256), active_dispatch_warps=1, **overlap),
        128: _decode(
            (256, 32, 256),
            active_dispatch_warps=2,
            early_cta_exit=True,
            warpgroup_reg_budget=_REG_BUDGET,
        ),
        256: _folded(
            64,
            _ONE_GROUP,
            cluster=(1, 1, 1),
            dispatch_choose_unroll=0,
            dispatch_count_loop=True,
        ),
        1024: _folded(64, 528, stages=2),
        8192: _folded(80, _ONE_GROUP),
    }


# Per-bucket defaults measured on H200 with block-permutation routing in
# October 2026, as complete tactics including strategy and pull fields. Each
# table serves only the shape it was measured on; other shapes keep the legacy
# heuristic. The legacy 8-bucket table in mxfp4_tuner still orders the geometry
# candidates, seeds the tail-pair candidates and backs the NV fallback.
_FUSED_DEFAULTS = {
    MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE: (
        (
            dict(
                hidden=7168,
                intermediate=3072,
                num_experts=384,
                world_size=4,
                num_topk=6,
            ),
            _k256_fused_defaults(),
        ),
        (
            dict(
                hidden=2560,
                intermediate=640,
                num_experts=512,
                world_size=2,
                num_topk=10,
            ),
            _k128_fused_defaults(),
        ),
        *(
            (dict(shape, world_size=8), table)
            for shape, table in (
                (
                    dict(hidden=2560, intermediate=640, num_experts=512, num_topk=10),
                    _qwen_ep8_defaults(),
                ),
                (
                    dict(hidden=7168, intermediate=3072, num_experts=384, num_topk=6),
                    _pro_ep8_defaults(),
                ),
                (
                    dict(hidden=4096, intermediate=2048, num_experts=256, num_topk=6),
                    _flash_ep8_defaults(),
                ),
            )
        ),
    ),
}


def _fused_default_table(
    routing_profile: str,
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
    num_topk: int | None = None,
) -> dict[int, dict[str, Any]]:
    """The table measured on this shape; ``num_topk=None`` matches any top-k."""
    profile = normalize_hopper_mxfp4_routing_profile(routing_profile)
    shape = dict(
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        world_size=world_size,
    )
    for reference, table in _FUSED_DEFAULTS.get(profile, ()):
        if all(reference[name] == value for name, value in shape.items()) and (
            num_topk is None or num_topk == reference["num_topk"]
        ):
            return table
    return {}


def _has_shared_default(max_tokens: int, routing_profile: str, **shape: int) -> bool:
    """Whether the shared FP4 defaults have an entry for this shape and bucket
    (at either FC2 scale block); it is used instead of a table entry."""
    return any(
        hopper_fp4_shared_default_tactic(
            max_tokens,
            routing_profile=routing_profile,
            fc2_act_scale_k=scale_k,
            **shape,
        )
        is not None
        for scale_k in (64, 128)
    )


def _table_key(table: Mapping[int, Any], max_tokens: int) -> int:
    """Smallest key at or above ``max_tokens``; the largest key above the table."""
    return next((key for key in sorted(table) if max_tokens <= key), max(table))


def hopper_mxfp4_default_capacities(
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
    num_topk: int,
    routing_profile: str = MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE,
) -> tuple[int, ...] | None:
    """Workspace capacities the shape's default table was measured at, or None
    for a shape without a table or with a table over the token buckets."""
    keys = tuple(
        sorted(
            _fused_default_table(
                routing_profile,
                hidden=hidden,
                intermediate=intermediate,
                num_experts=num_experts,
                world_size=world_size,
                num_topk=num_topk,
            )
        )
    )
    return keys if keys and keys != MXFP4_FUSED_DEFAULT_TOKEN_BUCKETS else None


# Token-tile widths for the folded M256 N64 defaults. One N72/N80 task holds an
# expert's 65-72/65-80 rows where N64 needs a second, nearly empty tile (H200
# measurements in TUNING.md); at equal tile counts the wider tiles measured 3-15%
# slower, so ties keep N64.
_ROW_TILE_WIDTHS = (64, 72, 80)


def _row_tile_variants(tactic: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    m, n, k = tactic["mma_tiler_mnk"]
    if (m, n) != (256, 64) or not tactic["fold_producer_warps"]:
        return {}
    # FC2 N8 tails and K256 FC1 readiness are N64-only protocols.
    return {
        width: dict(
            tactic,
            mma_tiler_mnk=(m, width, k),
            fc2_tail_n8=False,
            fc1_ready_mode="tile",
        )
        for width in _ROW_TILE_WIDTHS[1:]
    }


def _row_tiled(
    tactic: dict[str, Any], routed_rows: int, num_experts: int
) -> dict[str, Any]:
    """Re-tile for the fewest tasks per expert at the balanced row count."""
    variants = _row_tile_variants(tactic)
    if not variants:
        return tactic
    width = min(
        _ROW_TILE_WIDTHS,
        key=lambda w: (-(-routed_rows // (num_experts * w)), w),
    )
    return variants.get(width, tactic)


def hopper_mxfp4_fused_default_tactic(
    max_tokens: int,
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
    routing_profile: str = MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE,
    num_topk: int | None = None,
) -> dict[str, Any] | None:
    """Return the measured fused default, clamping above the table's largest key.

    The lookup takes the entry of the smallest key at or above ``max_tokens``.
    The 2-rank and 4-rank tables end at 32768 tokens; the 8-rank tables end at
    their largest measured capacity.

    With ``num_topk``, a folded M256 N64 default takes the token-tile width of
    64/72/80 that needs the fewest tiles for the balanced rows per expert,
    ``max_tokens * num_topk * world_size / num_experts``.

    Returns None for a shape or routing profile without a measured table,
    for a bucket the shared FP4 defaults serve (``num_topk`` given), or when
    the bucket's tactic is not eligible for this model/EP shape; the caller
    then keeps the shared default or the legacy heuristic.
    """
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if num_topk is not None and (type(num_topk) is not int or num_topk <= 0):
        raise ValueError("num_topk must be a positive integer")
    table = _fused_default_table(
        routing_profile,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        world_size=world_size,
        num_topk=num_topk,
    )
    if not table:
        return None
    if num_topk is not None and _has_shared_default(
        max_tokens,
        routing_profile,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        world_size=world_size,
        num_topk=num_topk,
    ):
        return None
    tactic = dict(table[_table_key(table, max_tokens)])
    if num_topk is not None:
        tactic = _row_tiled(tactic, max_tokens * num_topk * world_size, num_experts)
    try:
        resolve_mxfp4_tactic_optimizations(
            tactic,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_experts,
            world_size=world_size,
        )
    except ValueError:
        return None
    return tactic


def _shared_fp4_defaults() -> dict[str, tuple]:
    # Sparse per-bucket defaults shared by NVFP4, MXFP4 and INT4: each tactic
    # measured >=3% faster than the legacy choice on all three formats (H200,
    # block-permutation routing; TUNING.md). The other buckets of these shapes
    # measured neutral or slower and keep the format's own default. Every
    # tactic is already in each format's candidate domain, so tuning-cache
    # identities do not change.
    def unfolded(tile_n):
        return _strategy(
            _tactic(
                (256, tile_n, 128),
                group_hint=330,
                stages=1,
                cluster=(1, 1, 1),
                active_dispatch_warps=2,
                fc1_store_offload=True,
            )
        )

    n16 = unfolded(16)
    return {
        MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE: (
            (
                dict(
                    hidden=7168,
                    intermediate=3072,
                    num_experts=384,
                    world_size=8,
                    num_topk=6,
                ),
                {128: unfolded(32)},
            ),
            (
                dict(
                    hidden=2560,
                    intermediate=640,
                    num_experts=512,
                    world_size=4,
                    num_topk=10,
                ),
                {
                    8: n16,
                    16: n16,
                    32: n16,
                    64: n16,
                    128: n16,
                    512: _strategy(_folded_n64(128, 264, 1)),
                },
            ),
        ),
    }


_SHARED_FP4_DEFAULTS = _shared_fp4_defaults()


def hopper_fp4_shared_default_tactic(
    max_tokens: int,
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
    num_topk: int,
    routing_profile: str = MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE,
    fc2_act_scale_k: int = 64,
) -> dict[str, Any] | None:
    """The format-independent measured default of this shape and bucket.

    Returns None when the shape or bucket has no entry, or when the tactic
    cannot form the FC2-activation scale block; the caller then keeps its
    format's default.
    """
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_tuner import (
        is_hopper_mxfp4_tactic_h_block_compatible,
    )

    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    shape = dict(
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        world_size=world_size,
        num_topk=num_topk,
    )
    profile = normalize_hopper_mxfp4_routing_profile(routing_profile)
    table: dict[int, dict[str, Any]] = next(
        (
            table
            for reference, table in _SHARED_FP4_DEFAULTS.get(profile, ())
            if reference == shape
        ),
        {},
    )
    bucket = next(
        (b for b in MXFP4_FUSED_DEFAULT_TOKEN_BUCKETS if max_tokens <= b),
        MXFP4_FUSED_DEFAULT_TOKEN_BUCKETS[-1],
    )
    tactic = table.get(bucket)
    if tactic is None or not is_hopper_mxfp4_tactic_h_block_compatible(
        tactic, fc2_act_scale_k=fc2_act_scale_k
    ):
        return None
    return dict(tactic)


def select_mxfp4_density_default_tactic(
    max_tokens: int,
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
    num_topk: int,
    routing_profile: str = MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE,
    fc2_act_scale_k: int = 128,
    fc1_activation: str = "swiglu",
) -> dict[str, Any] | None:
    """Analytical density-based MXFP4 decode default for untabled multi-rank shapes."""
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_tuner import (
        is_hopper_mxfp4_tactic_h_block_compatible,
        is_hopper_mxfp4_tactic_shape_compatible,
    )

    if (
        type(max_tokens) is not int
        or max_tokens <= 0
        or type(num_topk) is not int
        or num_topk <= 0
        or type(hidden) is not int
        or hidden <= 0
        or type(intermediate) is not int
        or intermediate <= 0
        or type(num_experts) is not int
        or num_experts <= 0
        or type(world_size) is not int
        or world_size <= 1
        or num_experts % world_size != 0
        or (fc1_activation == "relu2" and fc2_act_scale_k != 128)
        or normalize_hopper_mxfp4_routing_profile(routing_profile)
        != MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE
    ):
        return None
    e_local = num_experts // world_size
    mu = (max_tokens * num_topk) / float(e_local)
    tile_k = 256 if (hidden % 256 == 0 and intermediate % 256 == 0) else 128
    if mu <= 4.0:
        tactic = _decode(
            (256, 8, tile_k),
            active_dispatch_warps=1,
            solo_dispatch_preamble=(max_tokens <= 64),
            early_cta_exit=(max_tokens <= 128),
            skip_empty_epilogue=True,
        )
    elif mu <= 8.0:
        tactic = _decode(
            (256, 16, tile_k),
            active_dispatch_warps=1,
            solo_dispatch_preamble=(max_tokens <= 64),
            early_cta_exit=(max_tokens <= 128),
            skip_empty_epilogue=True,
        )
    elif mu <= 40.0:
        tactic = _decode(
            (256, 32, tile_k),
            active_dispatch_warps=1 if tile_k == 256 else 2,
            compact=(tile_k == 256),
            solo_dispatch_preamble=(max_tokens <= 64),
            early_cta_exit=(max_tokens <= 128),
            skip_empty_epilogue=True,
        )
    else:
        return None
    if not is_hopper_mxfp4_tactic_shape_compatible(
        tactic, hidden=hidden, intermediate=intermediate
    ) or not is_hopper_mxfp4_tactic_h_block_compatible(
        tactic, fc2_act_scale_k=fc2_act_scale_k, fc1_activation=fc1_activation
    ):
        return None
    try:
        resolve_mxfp4_tactic_optimizations(
            tactic,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_experts,
            world_size=world_size,
        )
    except ValueError:
        return None
    return tactic


def mxfp4_fused_default_provenance(routing_profile: str) -> dict[str, Any] | None:
    """Bind the per-bucket defaults that join the candidates into the cache."""
    tables = _FUSED_DEFAULTS.get(
        normalize_hopper_mxfp4_routing_profile(routing_profile)
    )
    if tables is None:
        return None
    tactics = [tactic for _, table in tables for tactic in table.values()]
    # The candidate domain at a capacity follows that bucket's default, so the
    # bucket-to-tactic mapping is bound as well as the set of tactics.
    mapping = json.dumps(
        [
            [dict(reference), sorted(table.items(), key=lambda item: item[0])]
            for reference, table in tables
        ],
        sort_keys=True,
    )
    return {
        "eligibility": "measured_shape_tables_n72_n80_tilings_v2",
        "reference_shapes": [dict(reference) for reference, _ in tables],
        "candidate_union_sha256": mxfp4_optimization_candidate_sha256(
            [
                *tactics,
                *(v for t in tactics for v in _row_tile_variants(t).values()),
            ]
        ),
        "bucket_tables_sha256": hashlib.sha256(mapping.encode()).hexdigest(),
    }


def hopper_mxfp4_candidates(
    max_tokens: int,
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    world_size: int,
    routing_profile: str = MXFP4_BLOCK_PERMUTATION_ROUTING_PROFILE,
    include_fused_defaults: bool = True,
) -> list[dict[str, Any]]:
    """The single ordered strategy domain for fused offline and online tuning.

    Token capacity orders the geometry candidates and never changes strategy
    eligibility or selects an alternate source tree. For a shape with a
    measured table, the eligible per-bucket defaults follow, then the N72 and
    N80 tilings of this capacity's bucket default, so tuning always measures
    the untuned default (the row-tiled one included). NV seeds its own domain
    with ``include_fused_defaults=False``: those defaults were measured on
    MXFP4 only. Candidates with dispatch-side token-back are left out.
    """
    base = _ordered_base_candidates(
        max_tokens,
        hidden=hidden,
        intermediate=intermediate,
        routing_profile=routing_profile,
    )
    shape = dict(
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        world_size=world_size,
    )
    result = expand_mxfp4_optimization_candidates(base, **shape)
    extensions = list(_tail_pair_candidate_extensions())
    if include_fused_defaults:
        extensions += _fused_default_table(routing_profile, **shape).values()
        default = hopper_mxfp4_fused_default_tactic(
            max_tokens, routing_profile=routing_profile, **shape
        )
        if default is not None:
            extensions += _row_tile_variants(default).values()
    for candidate in extensions:
        try:
            resolve_mxfp4_tactic_optimizations(
                candidate,
                hidden=hidden,
                intermediate=intermediate,
                num_experts=num_experts,
                world_size=world_size,
            )
        except ValueError:
            continue
        if candidate not in result:
            result.append(dict(candidate))
    # Dispatch-side token-back (reuse / standalone warps) can give run-to-run
    # output differences (cause open), so tuning never selects it. An explicit
    # token_back_mode still can, as can the untuned defaults of the
    # published-exact routing profile above 512 tokens.
    return [
        candidate
        for candidate in result
        if candidate.get("token_back_mode", "epi_warps") == "epi_warps"
    ]


def mxfp4_optimization_candidate_sha256(tactics: Iterable[Mapping[str, Any]]) -> str:
    """Bind both the implementation version and exact complete candidate set."""
    serialized = {
        json.dumps(
            normalize_mxfp4_optimization_tactic(tactic),
            sort_keys=True,
            separators=(",", ":"),
        )
        for tactic in tactics
    }
    payload = {
        "implementation": MXFP4_OPTIMIZATION_VERSION,
        "candidates": sorted(serialized),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
