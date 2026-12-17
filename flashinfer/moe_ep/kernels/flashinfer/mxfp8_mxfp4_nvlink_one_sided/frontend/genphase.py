# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GenPhase frontend for Blackwell (SM100/103) and Rubin (SM107) over one engine.

Each architecture has its own config and workspace class: Blackwell builds the
engine with K32 block-scaled MMAs and its 512-column TMEM plan, Rubin with K64
MMAs on packed E2M1 weights and its own capacities. It does not import
FlashInfer's own Rubin MegaMoE frontend or sources.
"""

from __future__ import annotations

import dataclasses
import math
import os
from typing import Literal

import torch

from .block_scaled import (
    BlockScaledMoeConfig,
    BlockScaledSymmBuffer,
    _expected_weight_shapes,
    _validate_shared_weight_legs,
    _validate_weight_leg,
    block_scaled_mega_launch_thunk as sm100_genphase_mega_launch_thunk,
    block_scaled_mega_moe as sm100_genphase_mega_moe,
    chosen_token_tile_n,
    largest_expected_expert_load,
)

from .kernel_helpers import (
    concatenate_block_scaled_weights as concatenate_genphase_weights,
    preprocess_block_scaled_weights as preprocess_genphase_weights,
    preprocess_prequantized_block_scaled_weights as preprocess_genphase_prequantized_weights,
    quantize_mxfp8_block32 as quantize_genphase_mxfp8,
)


@dataclasses.dataclass(frozen=True)
class Sm100GenphaseMoeConfig(BlockScaledMoeConfig):
    """MXFP8 E4M3 or MXFP4-weight x MXFP8, BF16 combine, grouped GenPhase on SM100/103.

    Runs SwiGLU or SiTU (``activation``); the fused shared expert runs SwiGLU.

    Defaults to N128/CGA4; N64 and N128 at CGA2 and N64/CGA4 are explicit
    alternatives, and ``nvlink_one_sided_tiling`` picks among them by expected expert load.
    """

    kernel_variant: Literal["inference", "genphase"] = "genphase"
    cluster_shape_mn: tuple[int, int] = (4, 1)
    fc2_use_bulk: bool = True

    @property
    def instruction_k(self) -> int:
        return 32

    @property
    def resolved_mma_tiler_mnk(self) -> tuple[int, int, int]:
        return self.mma_tiler_mnk or (256, 128, 128)

    def __post_init__(self) -> None:
        super().__post_init__()
        geometry = (self.resolved_mma_tiler_mnk, self.cluster_shape_mn)
        if (
            self.kernel_variant != "genphase"
            or self.quant_kind not in ("mxfp8_e4m3", "mxfp4_mxfp8")
            or geometry
            not in (
                ((256, 128, 128), (4, 1)),
                ((256, 128, 128), (2, 1)),
                ((256, 64, 128), (4, 1)),
                ((256, 64, 128), (2, 1)),
                ((256, 192, 128), (2, 1)),
                ((256, 240, 128), (2, 1)),
            )
            or self.schedule_policy[0] != "grouped"
        ):
            raise ValueError(
                "Blackwell GenPhase requires MXFP8 E4M3 or MXFP4 x MXFP8, tile "
                "(256, 64 or 128, 128) at cluster (2, 1) or (4, 1) and grouped "
                "scheduling."
            )


@dataclasses.dataclass(frozen=True)
class Sm107GenphaseMoeConfig(Sm100GenphaseMoeConfig):
    """The same GenPhase configuration on SM107: K64 block-scaled MMAs and 327 KiB SMEM.

    Overrides ``resolved_token_ab_stages`` so N128 on SM107 uses the shared
    single-barrier ring (17x17) instead of the SM100/SM103 227 KiB split ring.
    """

    @property
    def instruction_k(self) -> int:
        return 64

    @property
    def resolved_token_ab_stages(self) -> int:
        if self.token_ab_stages is not None:
            return self.token_ab_stages
        if self.resolved_mma_tiler_mnk[1] == 128:
            return 0
        return super().resolved_token_ab_stages


# The dispatch rule's bound on a tactic of C tokens per rank (``dispatch_protocol``):
# the rows a rank receives, ``C * num_topk`` routes of ``hidden`` E4M3 bytes and
# ``hidden / 32`` UE8M0 scales, which land and are verified before their expert's
# FC1 opens, the Sentinel cost that delays its first FC1 tile as C grows.
SENTINEL_MAX_ROUTED_BYTES = 12 * 1024 * 1024
# The synchronization protocols a layer can run (``nvlink_one_sided_tiling``'s
# ``sync_protocol``) and the dispatch each one selects: "sentinel" the Sentinel
# dispatch with the Sentinel combine, "fence" the pull dispatch with the Fence
# (counter) combine; "auto" takes the dispatch rule.
SYNC_PROTOCOLS = ("auto", "fence", "sentinel")
SYNC_PROTOCOL_DISPATCH = {"sentinel": "sentinel", "fence": "pull"}
SINGLE_GROUP_MAX_TOKENS = 256
PULL_LAZY_CLAIMS_MIN_TOKENS = 512
# The window model of a fused shared expert's entry head (``shared_head_token_tiles``
# "window"), measured on B300 at EP8 (DeepSeek-V4.1-Flash, H=5120, one shared expert,
# before the power cap engages): the pull dispatch's window before its first routed
# FC1 tile, a fixed part plus the routes a rank receives at a rate in bytes per us;
# the Sentinel dispatch's window; when the head's first tiles start, from kernel entry
# or once the launch has chosen its token tile configuration; and the bytes per us
# one SM loads into its operand stages while every SM runs head tiles, which bound
# the head (the E4M3 weights and the tokens come from L2).
PULL_WINDOW_FIXED_US = 21.0
PULL_WINDOW_ROUTE_BYTES_PER_US = 2.5e7
SENTINEL_WINDOW_US = 10.0
SHARED_HEAD_ENTRY_START_US = 2.0
SHARED_HEAD_CHOICE_START_US = 7.0
SHARED_HEAD_SM_BYTES_PER_US = 9.0e4


def token_tile_n(expected_load: float) -> int:
    """Token tile N for an expected per-expert load (tokens).

    While few experts need a second N64 token block (an expected load up to 56)
    the N64 tile wastes the fewest MMA columns. Above that the tile is sized for
    the largest expert, estimated as ``load + 1.6 * sqrt(load)``: N128 while it
    holds that expert, as the tile with the deepest operand pipeline. Past it the
    expert takes the fewest tiles of at most 240 rows (two disjoint TMEM
    accumulator stages), since every tile streams the expert's weights again;
    N192 and N240 split an expert's rows evenly over its tiles, and the tile is
    the narrower of the two that holds that share. Each tile's MMAs run at its
    own instruction N, so a tile's width costs pipeline depth, not MMA columns.
    """
    if expected_load <= 56:
        return 64
    largest = largest_expected_expert_load(expected_load)
    if largest <= 140:
        return 128
    share = largest / math.ceil(largest / 240)
    return 192 if share <= 192 else 240


def pull_dispatch_window_us(
    max_tokens_per_rank: int, num_topk: int, hidden: int
) -> float:
    """Time from kernel entry to the pull dispatch's first routed FC1 tile, in us.

    The plan and the walk's first fetches: ``PULL_WINDOW_FIXED_US`` plus the
    rank's routes (``num_topk`` per token of the capacity, E4M3 data and one
    UE8M0 scale per 32 values each) at ``PULL_WINDOW_ROUTE_BYTES_PER_US``.
    """
    row_bytes = hidden + hidden // 32
    return (
        PULL_WINDOW_FIXED_US
        + max_tokens_per_rank * num_topk * row_bytes / PULL_WINDOW_ROUTE_BYTES_PER_US
    )


def dispatch_window_us(
    dispatch: str,
    max_tokens_per_rank: int,
    world_size: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
) -> float:
    """Time from kernel entry to the first routed FC1 tile under a dispatch protocol, in us.

    ``pull_dispatch_window_us``, or ``SENTINEL_WINDOW_US`` for the Sentinel
    dispatch, whose experts become ready as their rows are verified.
    """
    if dispatch == "pull":
        return pull_dispatch_window_us(max_tokens_per_rank, num_topk, hidden)
    return SENTINEL_WINDOW_US


def shared_head_token_tiles(
    window_us: float,
    *,
    hidden: int,
    shared_intermediate: int,
    tile_rows: int,
    token_tiles: int,
    clusters: int,
    after_choice: bool,
) -> int:
    """Token tiles of a fused shared expert whose FC1 tiles the entry head finishes before ``window_us``.

    The head starts at ``SHARED_HEAD_ENTRY_START_US`` (``SHARED_HEAD_CHOICE_START_US``
    where it waits for the token tile choice) on the ``clusters`` the main
    kernel holds then. A head tile's CTA loads its 128 weight rows and half the
    tile's ``tile_rows`` tokens, ``hidden`` E4M3 values and one UE8M0 scale per
    32 each, at ``SHARED_HEAD_SM_BYTES_PER_US``; the head holds the tiles that
    take until the window, as whole token tiles of ``2 * shared_intermediate /
    256`` FC1 tiles, at least one.
    """
    start_us = (
        SHARED_HEAD_CHOICE_START_US if after_choice else SHARED_HEAD_ENTRY_START_US
    )
    cta_bytes = (128 + tile_rows / 2) * (hidden + hidden // 32)
    tile_us = cta_bytes / SHARED_HEAD_SM_BYTES_PER_US
    tiles = max(0.0, window_us - start_us) * clusters / tile_us
    blocks = 2 * shared_intermediate // 256
    return min(token_tiles, max(1, int(tiles) // blocks))


def dispatch_protocol(max_tokens_per_rank: int, num_topk: int, hidden: int) -> str:
    """Dispatch protocol the rule picks for a capacity: ``sentinel`` or ``pull``; the combine follows it.

    The rule of ``sync_protocol="auto"`` (``nvlink_one_sided_tiling``): the
    Sentinel dispatch while the rows a rank receives, ``max_tokens_per_rank *
    num_topk`` routes of ``hidden`` E4M3 bytes and ``hidden / 32`` scales, take
    at most ``SENTINEL_MAX_ROUTED_BYTES``; the pull dispatch above. The Sentinel
    dispatch runs under the Sentinel combine and the pull dispatch under the
    counter (Fence) combine (``nvlink_one_sided_tiling``).

    The two dispatches differ in when the first FC1 tile can start. The pull
    dispatch's plan needs only each source's count rows, and its walk fetches
    in processing order and releases FC1 as the rows land, so its first FC1
    tile starts at about the same time at any capacity. The Sentinel dispatch
    pushes the payload at kernel entry, but an expert's FC1 opens only once
    every row of the expert has landed and been verified byte by byte, so its
    first FC1 tile starts later as a rank's routed rows grow with the capacity.
    Its plan does not bound it: the planners poll the sources' count rows and
    their own source's id plane, so the plan's cost does not follow the EP size
    times the capacity, and the rule does not depend on the EP size.

    In exchange the Sentinel dispatch saves the pull's wait for every rank's
    tail signal, its walking CTAs' SMs and its fetch of a token once per local
    route rather than once per target rank. It stays ahead while its first FC1
    tile starts no more than that saving after the pull's, which the
    routed-bytes bound marks.
    """
    row_bytes = hidden + hidden // 32
    if max_tokens_per_rank * num_topk * row_bytes <= SENTINEL_MAX_ROUTED_BYTES:
        return "sentinel"
    return "pull"


def sentinel_max_tokens(num_topk: int, hidden: int) -> int:
    """The largest tokens per rank at which ``dispatch_protocol`` picks the Sentinel dispatch (0: none)."""
    return SENTINEL_MAX_ROUTED_BYTES // (num_topk * (hidden + hidden // 32))


def tactic_capacities(
    max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    sync_protocol: str = "auto",
) -> tuple:
    """Capacities of a workspace's tactics, in tokens per rank, rising to ``max_tokens_per_rank``.

    A call runs the first tactic whose capacity reaches the largest token count
    of the call over the EP ranks, the engine ``nvlink_one_sided_tiling``
    gives that capacity: one tactic per power of two below the workspace's
    capacity and one at the capacity itself, and under ``"auto"`` one at
    ``sentinel_max_tokens``, so every call runs the protocol
    ``dispatch_protocol`` picks for its largest count. The tiling's thresholds
    in tokens per rank are powers of two or the Sentinel bound; between them
    the token tile follows the expected load, and the main kernel picks its
    N128 alternate from each call's plan. Each tactic compiles its own kernel
    (``BlockScaledSymmBuffer``), so a workspace compiles one per power of two,
    not one per token count.
    """
    if sync_protocol not in SYNC_PROTOCOLS:
        raise ValueError(
            f"sync_protocol must be one of {SYNC_PROTOCOLS}, got {sync_protocol!r}"
        )
    capacities = {max_tokens_per_rank}
    capacity = 1
    while capacity < max_tokens_per_rank:
        capacities.add(capacity)
        capacity *= 2
    bound = sentinel_max_tokens(num_topk, hidden)
    if sync_protocol == "auto" and bound >= 1:
        capacities.add(min(bound, max_tokens_per_rank))
    return tuple(sorted(capacities))


def nvlink_one_sided_tiling(
    max_tokens_per_rank: int,
    world_size: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    sync_protocol: str = "auto",
    *,
    architecture: str = "sm_100",
) -> dict:
    """Engine geometry, schedule and protocols for a capacity, as config keyword arguments.

    ``sync_protocol`` picks the dispatch: ``"auto"`` by ``dispatch_protocol``'s
    rule, ``"sentinel"`` the Sentinel dispatch and ``"fence"`` the pull dispatch
    at any capacity (``SYNC_PROTOCOL_DISPATCH``). The combine and every schedule
    field below that depends on the dispatch follow the dispatch picked, so a
    protocol forced to the one the rule picks gives the same fields.

    The expected load of one local expert is ``max_tokens_per_rank * world_size *
    num_topk / num_experts`` tokens and picks the token tile (``token_tile_n``);
    from N128 up one FC2 staging stage leaves SMEM for another AB stage. CGA2 uses
    every SM, and atomic work claims keep the CTAs evenly loaded.

    Up to ``SINGLE_GROUP_MAX_TOKENS`` tokens per rank one schedule group larger than any
    FC1 tile count runs all FC1 tiles before any FC2 tile, so FC2 never waits on
    FC1. Above it groups of whole experts spread the FC2 tiles, and with them the
    combine traffic, over the kernel instead of bunching every push into its last
    quarter; the kernel sizes them in rounds of its clusters (the hint left None,
    ``_resolve_schedule_hint``). The groups are pipelined: a group's FC2 tiles
    are claimed among the next group's FC1 tiles, so the pushes leave at the
    rate of the whole engine rather than during a group's FC2 third, an FC2
    tile's FC1 tiles have had a whole group's time to finish, and no cluster
    waits for a group's FC1 tiles to drain before it can take FC2 work. That
    matters most where a rank's experts are uneven: hot experts come first in
    the processing order, and their FC2 tiles would otherwise queue behind their
    own FC1 tiles. Under the pull dispatch the pipelined groups are half the
    size: a target rank's incoming link carries
    its fetches and its peers' pushes together, close to the engine's own time,
    and the pushes of the last group's FC2 tiles, which no FC1 tile is left to
    space out, leave faster than the link drains them. Halving the group halves
    that last burst and starts the pushes a group earlier. From
    ``COMBINE_WARP_STORES_MIN_TOKENS`` the FC2 epilogue there also pushes with
    warp-wide stores (``combine_warp_stores``): bulk copies into peers' slots
    drain at the link's pace through the TMA unit that also issues the
    mainloop's loads. From
    ``PULL_LAZY_CLAIMS_MIN_TOKENS`` the pull dispatch claims work lazily: a
    cluster takes its next tile only once the current one has passed its readiness
    gate, so FC2 tiles are not claimed long before their FC1 tiles finish and the
    last tiles go to the clusters that free up first.

    The combine follows the dispatch. The Sentinel dispatch runs with the
    Sentinel combine, which only resets the combine slots the reduce consumed.
    The pull dispatch runs with the counter (Fence) combine, whose tail
    signals, which every rank's end-of-round kernel waits for, are what order
    every peer's fetches of a rank's staged activations before that rank
    stages again.
    """
    if sync_protocol not in SYNC_PROTOCOLS:
        raise ValueError(
            f"sync_protocol must be one of {SYNC_PROTOCOLS}, got {sync_protocol!r}"
        )
    expected_load = max_tokens_per_rank * world_size * num_topk / num_experts
    tile_n = token_tile_n(expected_load)
    dispatch = SYNC_PROTOCOL_DISPATCH.get(sync_protocol) or dispatch_protocol(
        max_tokens_per_rank, num_topk, hidden
    )
    # At C=128 under Sentinel dispatch, run N128 with an N64 runtime alternate:
    # skewed routing uses N128 (with fc2_b_live_rows@N128 for cold experts)
    # while balanced routing dynamically picks N64 at zero overhead. Keep C<=64
    # on N64 where no expert needs >64 rows.
    if dispatch == "sentinel" and tile_n == 64 and max_tokens_per_rank >= 128:
        tile_n = 128
    single_group = max_tokens_per_rank <= SINGLE_GROUP_MAX_TOKENS
    # On SM107 (327 KiB SMEM) at large batch (capacity >= 2048) with >= 2
    # subtiles, split the epilogue across 2 warpgroups (8 warps, 192/64 regs)
    # with 2 FC2 TMA stages, TMA bulk combine stores (combine_warp_stores=False),
    # and read-only per-tile bulk waits (fc2_wait_read=True).
    sm107_large_epi8 = (
        architecture == "sm_107"
        and max_tokens_per_rank >= 2048
        and dispatch == "pull"
        and tile_n >= 128
    )
    # SM107 has 327 KiB SMEM, so N128 (and large-batch 2-WG epilogue) keep
    # fc2_tma_stages=2 without giving up AB pipeline stages; SM100/SM103
    # (227 KiB SMEM) use 1 stage from N128 up.
    if tile_n == 64:
        fc2_tma_stages = None
    elif architecture == "sm_107" and (tile_n == 128 or sm107_large_epi8):
        fc2_tma_stages = 2
    else:
        fc2_tma_stages = 1
    fields = dict(
        mma_tiler_mnk=(256, tile_n, 128),
        cluster_shape_mn=(2, 1),
        fc2_tma_stages=fc2_tma_stages,
        schedule_policy=("grouped", 4096 if single_group else None),
        pipelined_groups=not single_group,
        lazy_claims=(
            True
            if dispatch == "pull" and max_tokens_per_rank >= PULL_LAZY_CLAIMS_MIN_TOKENS
            else None
        ),
        work_id_mode="atomic_counter",
        epi_flag_batches=(1, 2),
        dispatch_protocol=dispatch,
        combine_protocol="sentinel" if dispatch == "sentinel" else "counter",
    )
    if sm107_large_epi8:
        fields["epilogue_warps"] = 8
        fields["combine_warp_stores"] = False
        fields["fc2_wait_read"] = True
    return fields


# Config fields that select engine geometry and scheduling without changing the
# problem, the I/O tensors, the weight layout or the protocols: the keys of
# ``nvlink_one_sided_tiling`` but the protocols, which its ``sync_protocol``
# picks, and the remaining performance fields.
TUNING_FIELDS = frozenset(
    {
        "mma_tiler_mnk",
        "cluster_shape_mn",
        "fc2_tma_stages",
        "schedule_policy",
        "pipelined_groups",
        "work_id_mode",
        "epi_flag_batches",
        "weight_evict",
        "entry_prefetch_bytes",
        "token_ab_stages",
        "alternate_token_tile_n",
        "alternate_token_ab_stages",
        "alternate_weight_evict",
        "token_tile_choice",
        "comm_pusher_ctas",
        "comm_push_depth",
        "comm_pull_depth",
        "comm_pull_chunk_rows",
        "comm_pull_lead_rows",
        "comm_exchange_ctas",
        "pull_warps",
        "gather_b_warps",
        "pull_walk_dedup",
        "pull_tile_ready",
        "sentinel_tile_ready",
        "fc1_token_pool",
        "fc1_token_pool_fallback",
        "gather_padding_spread",
        "max_sm_count",
        "lazy_claims",
        "claim_lead_k_tiles",
        "discard_combine_slots",
        "combine_warp_stores",
        "fc2_wait_read",
        "epilogue_warps",
        "shared_expert_entry",
        "shared_fc2_placement",
        "shared_alternate_token_tile",
        "shared_head_token_tiles",
    }
)


class Sm100GenphaseSymmBuffer(BlockScaledSymmBuffer):
    """Blackwell workspace; staging and launch follow the shared block-scaled API."""

    config: Sm100GenphaseMoeConfig
    shared_workspace: torch.Tensor | None
    local_workspace: torch.Tensor | None

    # SM100 and SM103 have the same block-scaled atom and TMEM capacity.
    # The compiler target below remains native to the actual device.
    _architecture = "sm_100"
    _mma_k_mode = "1x"

    @staticmethod
    def _require_device() -> None:
        cc = torch.cuda.get_device_capability()
        if cc not in ((10, 0), (10, 3)):
            raise RuntimeError(f"Blackwell GenPhase requires SM100/103; got {cc}.")

    @staticmethod
    def _configure_dsl() -> None:
        cc = torch.cuda.get_device_capability()
        target = f"sm_{cc[0]}{cc[1]}a"
        configured = os.environ.get("CUTE_DSL_ARCH")
        if configured not in (None, target, target.removesuffix("a")):
            raise RuntimeError(
                f"GenPhase requires CUTE_DSL_ARCH={target}; got {configured!r}."
            )
        os.environ["CUTE_DSL_ARCH"] = target
        from flashinfer.cute_dsl.availability import _dsl_captured_arch

        if _dsl_captured_arch() not in (target, target.removesuffix("a")):
            raise RuntimeError(
                f"Restart Python with CUTE_DSL_ARCH={target} before importing CuTe DSL."
            )

    def __init__(
        self, config: Sm100GenphaseMoeConfig, process_group=None, tactics=None
    ) -> None:
        if not isinstance(config, Sm100GenphaseMoeConfig):
            raise TypeError("Blackwell GenPhase requires Sm100GenphaseMoeConfig.")
        super().__init__(config, process_group, tactics)

    def retune(self, knobs) -> None:
        """Collectively replace kernel storage before capture, preserving I/O views.

        Only ``TUNING_FIELDS`` may change, to values the config validates; they
        apply to every tactic. Call it on an unpooled workspace, on every rank
        with the same knobs.
        """
        from . import comm

        comm.ensure_not_capturing("Blackwell GenPhase retune")
        if self._destroyed:
            raise RuntimeError("cannot retune a destroyed workspace")
        if not isinstance(knobs, dict) or not set(knobs) <= TUNING_FIELDS:
            raise ValueError("invalid Blackwell GenPhase tuning knobs")
        config = dataclasses.replace(self.config, **knobs)
        if config.resolved_die_local_weights != self.config.resolved_die_local_weights:
            raise ValueError(
                "retune cannot change resolved_die_local_weights because weights keep their layout"
            )
        new_tactics = tuple(
            dataclasses.replace(tactic, **knobs) for tactic in self.tactics
        )
        if config == self.config and new_tactics == self.tactics:
            return
        tactics = self._build_tactics(new_tactics)
        torch.cuda.synchronize()
        self._release_tactics()
        self._launch_kwargs = self._launch_weights = None
        self._pre_reduced_activation = self._pre_reduced_activation_sf = None
        self.config = config
        self._tactics = tactics
        self.kernel = tactics[-1].kernel
        self._selected = self._launched = tactics[-1]
        self._selected_max_tokens = None
        self._allocate_kernel_workspace()


class Sm107GenphaseSymmBuffer(Sm100GenphaseSymmBuffer):
    """Rubin workspace of the same engine; staging and launch are Blackwell's."""

    config: Sm107GenphaseMoeConfig

    _architecture = "sm_107"
    _mma_k_mode = "2x"

    @staticmethod
    def _require_device() -> None:
        cc = torch.cuda.get_device_capability()
        if cc != (10, 7):
            raise RuntimeError(f"Rubin GenPhase requires SM107; got {cc}.")

    def __init__(
        self, config: Sm107GenphaseMoeConfig, process_group=None, tactics=None
    ) -> None:
        if not isinstance(config, Sm107GenphaseMoeConfig):
            raise TypeError("Rubin GenPhase requires Sm107GenphaseMoeConfig.")
        super().__init__(config, process_group, tactics)


def genphase_symm_buffer_type(
    config: Sm100GenphaseMoeConfig,
) -> type[Sm100GenphaseSymmBuffer]:
    """The workspace class of ``config``'s architecture."""
    if isinstance(config, Sm107GenphaseMoeConfig):
        return Sm107GenphaseSymmBuffer
    return Sm100GenphaseSymmBuffer


def validate_genphase_weights(transformed, config, device: torch.device) -> None:
    """Validate external GenPhase weights without allocating a workspace.

    Legacy SM100 transformed weights have a different physical layout and
    cannot be reused as a GenPhase payload. Under die-local weights a pair
    prepared without them is accepted in its own layout: the launch paths
    convert it once, on the first launch. With a shared expert the tuple
    carries its FC1 and FC2 legs after the routed ones.
    """
    legs = 4 if config.shared_expert else 2
    if not isinstance(transformed, tuple) or len(transformed) != legs:
        raise ValueError(
            "GenPhase transformed weights must be a (fc1, fc2) tuple"
            + (
                ", then the shared expert's (fc1, fc2)."
                if config.shared_expert
                else "."
            )
        )
    _validate_shared_weight_legs(transformed[2:] or None, config, device)
    transformed = transformed[:2]
    if config.resolved_die_local_weights and not any(
        isinstance(leg, tuple)
        and len(leg) > 0
        and getattr(leg[0], "_mega_die_local", False)
        for leg in transformed
    ):
        config = dataclasses.replace(config, die_local_weights=False)
    fc1_shape, fc2_shape, fc1_sf, fc2_sf = _expected_weight_shapes(config)
    for name, leg, shape, sf in (
        ("fc1", transformed[0], fc1_shape, fc1_sf),
        ("fc2", transformed[1], fc2_shape, fc2_sf),
    ):
        _validate_weight_leg(name, leg, shape, sf, config, device)


__all__ = [
    "TUNING_FIELDS",
    "sentinel_max_tokens",
    "tactic_capacities",
    "chosen_token_tile_n",
    "concatenate_genphase_weights",
    "Sm100GenphaseMoeConfig",
    "Sm100GenphaseSymmBuffer",
    "Sm107GenphaseMoeConfig",
    "Sm107GenphaseSymmBuffer",
    "genphase_symm_buffer_type",
    "preprocess_genphase_weights",
    "preprocess_genphase_prequantized_weights",
    "validate_genphase_weights",
    "quantize_genphase_mxfp8",
    "sm100_genphase_mega_launch_thunk",
    "sm100_genphase_mega_moe",
]
