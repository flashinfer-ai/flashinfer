# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host-only workload features shared by Hopper MoE launch selectors.

world_size is the expert-parallel communicator size. intermediate is the
FFN width; forward runners expose twice that width for the gate/up matrix.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

_HOPPER_REFERENCE_SMS = 132
_WHOLE_GROUP_HINT = 1 << 20


def classify_hopper_board(device_name: str = "") -> str:
    """Map a CUDA device name to a Hopper board tier ('h200', 'h100', or 'other')."""
    if "H200" in device_name:
        return "h200"
    if "H100" in device_name:
        return "h100"
    return "other"


def routed_tokens_per_expert(
    tokens_per_rank: int, num_topk: int, world_size: int, num_total_experts: int,
) -> int:
    """Ceil of the average expert load for equal token counts on EP ranks."""
    if min(tokens_per_rank, num_topk, world_size, num_total_experts) <= 0:
        raise ValueError("token / topk / rank / expert counts must be positive")
    routes = tokens_per_rank * num_topk * world_size
    return (routes + num_total_experts - 1) // num_total_experts


@dataclass(frozen=True)
class HopperMoeWorkload:
    tokens_per_rank: int
    num_topk: int
    world_size: int
    num_total_experts: int
    hidden: int
    intermediate: int

    def __post_init__(self):
        if min(self.tokens_per_rank, self.num_topk, self.world_size,
               self.num_total_experts, self.hidden, self.intermediate) <= 0:
            raise ValueError("workload dimensions must be positive")
        if self.num_topk > self.num_total_experts:
            raise ValueError("topk cannot exceed the total expert count")
        if self.num_total_experts % self.world_size:
            raise ValueError("total experts must be divisible by EP size")

    @property
    def routed_tokens_per_rank(self) -> int:
        return self.tokens_per_rank * self.num_topk

    @property
    def experts_per_rank(self) -> int:
        return self.num_total_experts // self.world_size

    @property
    def mean_tokens_per_expert(self) -> float:
        return self.routed_tokens_per_rank / self.experts_per_rank

    @property
    def tokens_per_expert(self) -> int:
        return routed_tokens_per_expert(
            self.tokens_per_rank, self.num_topk, self.world_size,
            self.num_total_experts,
        )

    @property
    def local_weight_elements(self) -> int:
        return 3 * self.hidden * self.intermediate * self.experts_per_rank


def short_expanding_projection(workload: HopperMoeWorkload) -> bool:
    """At most four FP8 scale blocks per row, with an expanding aligned FFN.

    This is a transfer/epilogue cost class, independent of expert count or
    any model identity. Widths outside this class retain the general policy.
    """
    return (
        workload.hidden % 128 == 0 and 0 < workload.hidden // 128 <= 4
        and workload.intermediate % 128 == 0
        and 2 * workload.hidden <= workload.intermediate
        and 4 * workload.intermediate <= 9 * workload.hidden
    )


def compact_reducing_projection(workload: HopperMoeWorkload) -> bool:
    """Aligned, contracting projections with a moderate per-expert weight set.

    Bound the FC2 matrix to 2--4 Mi elements. This permits several widths
    and aspect ratios instead of identifying one complete model shape.
    """
    return (
        workload.hidden % 256 == 0 and workload.intermediate % 256 == 0
        and 2 * workload.intermediate <= workload.hidden <= 4 * workload.intermediate
        and 2 * 1024**2 < workload.hidden * workload.intermediate <= 4 * 1024**2
    )


def use_h200_high_topk_dispatch(
    world_size: int, num_topk: int, mean_tokens_per_expert: float, *, blockwise_training: bool = False,
) -> bool:
    """Dense EP8 fanout where one input pull serves several local expert rows."""
    min_density = 768 if blockwise_training else 3072
    return world_size == 8 and num_topk >= 2 * world_size and min_density <= mean_tokens_per_expert <= 16384


def workload_from_forward_context(
    tokens_per_rank: int, *, num_topk: Optional[int], world_size: Optional[int],
    num_total_experts: Optional[int], hidden: Optional[int],
    intermediate_gateup: Optional[int],
) -> Optional[HopperMoeWorkload]:
    """Normalize complete forward context; incomplete legacy calls return None."""
    if any(value is None for value in (
        num_topk, world_size, num_total_experts, hidden, intermediate_gateup,
    )):
        return None
    if intermediate_gateup <= 0 or intermediate_gateup % 2:
        raise ValueError("forward gate/up width must be positive and even")
    return HopperMoeWorkload(
        tokens_per_rank, num_topk, world_size, num_total_experts,
        hidden, intermediate_gateup // 2,
    )


@dataclass(frozen=True)
class HopperForwardGeometry:
    """Host-side launch geometry; independent of CUDA imports and model names."""
    swap_ab: bool
    pingpong: bool
    mma_tiler_mnk: Tuple[int, int, int]
    cluster_shape_mnk: Tuple[int, int, int]
    group_hint: Optional[int] = 264
    tail_split_pairs: bool = False
    active_dispatch_warps: int = 1
    epi_flag_batch: Tuple[int, int] = (2, 4)
    cluster_scale: float = 1.0
    dispatch_pull_depth: int = 1
    token_back_mode: str = "epi_warps"
    # Load-aware FC1 grouping with group_hint as the fallback (grouping_policy).
    adaptive_grouping: bool = False

    def __post_init__(self):
        if self.dispatch_pull_depth not in (1, 2, 4, 8):
            raise ValueError("dispatch_pull_depth must be 1, 2, 4 or 8")
        if self.dispatch_pull_depth > 1 and self.active_dispatch_warps != 1:
            raise ValueError("deep pull pipeline requires one dispatch warp")
        if not 0 < self.cluster_scale <= 1:
            raise ValueError("cluster_scale must be in (0, 1]")
        if len(self.epi_flag_batch) != 2 or min(self.epi_flag_batch) <= 0:
            raise ValueError("epi_flag_batch needs two positive counts")

    def config_kwargs(self, *, fp8: bool = False):
        values = dict(
            swap_ab=self.swap_ab, pingpong=self.pingpong,
            mma_tiler_mnk=self.mma_tiler_mnk,
            cluster_shape_mnk=self.cluster_shape_mnk,
            group_hint=self.group_hint, tail_split_pairs=self.tail_split_pairs,
            token_back_mode=self.token_back_mode,
            epi_flag_batch=self.epi_flag_batch, cluster_scale=self.cluster_scale,
        )
        if fp8:
            values["active_dispatch_warps"] = self.active_dispatch_warps
            values["dispatch_pull_depth"] = self.dispatch_pull_depth
            values["adaptive_grouping"] = self.adaptive_grouping
        return values


def _forward_geometry(swap, m, n, k, cga=(1, 1), *, pingpong=False,
                      tail=False, warps=1, group=264, flag_batch=(2, 4),
                      cluster_scale=1.0, pull_depth=1, token_back="epi_warps",
                      adaptive_group=False):
    return HopperForwardGeometry(
        swap, pingpong, (m, n, k), (*cga, 1), group, tail, warps, flag_batch,
        cluster_scale, pull_depth, token_back, adaptive_group,
    )


def _whole_fc1_group(workload: HopperMoeWorkload, token_tile: int = 8,
                     weight_tile: int = 128) -> int:
    """Bound all Swap-AB tasks, including skewed expert padding."""
    return ((2 * workload.intermediate + weight_tile - 1) // weight_tile) * (
        (workload.routed_tokens_per_rank * workload.world_size + token_tile - 1)
        // token_tile
        + workload.experts_per_rank
    )


def wave_aligned_swapab_group_hint(
    *,
    max_active_clusters: int,
    intermediate_gateup: int,
    tile_m: int,
    token_tile: int,
    cluster_m: int,
    experts_per_rank: int,
    mean_tokens_per_expert: float,
    routed_tokens_per_rank: int,
) -> int:
    """Choose a wave-aligned Swap-AB ``group_hint`` to avoid 2-wave FC1 overflow.

    The fused FC1+FC2 scheduler greedily adds experts while
    ``cumulative_fc1 < base_fc1 + group_hint``. An unaligned threshold (such as
    ``132`` or ``264`` when each expert takes ``16`` or ``32`` FC1 tiles)
    overshoots a single CTA wave and forces a subset of CTAs into a second FC1
    wave while siblings spin on ``fc1_done``.

    Two regimes:
    1. Small total FC1 work (<= 1.5 waves): keep all experts in one group
       (``1 << 20``) to avoid an unnecessary group-boundary barrier.
    2. Multi-wave work (> 1.5 waves): cap each group at
       ``(floor(G / fc1_m) - margin) * fc1_m`` where ``margin = 1`` once
       Poisson routing variance routinely pushes experts to >= 2 token blocks
       (``mu + 2.5 * sqrt(mu) > token_tile``) and ``0`` otherwise.
    """
    if max_active_clusters <= 0 or tile_m <= 0 or cluster_m <= 0 or token_tile <= 0:
        return max(1, max_active_clusters)
    fc1_m = (intermediate_gateup + tile_m * cluster_m - 1) // (tile_m * cluster_m)
    if fc1_m <= 0:
        return max_active_clusters
    est_active_experts = min(experts_per_rank, max(1, routed_tokens_per_rank))
    est_blocks_per_expert = max(1, math.ceil(mean_tokens_per_expert / token_tile))
    est_total_fc1 = est_active_experts * est_blocks_per_expert * fc1_m
    if est_total_fc1 * 2 <= 3 * max_active_clusters:
        return _WHOLE_GROUP_HINT
    full_slots = max_active_clusters // fc1_m
    if full_slots <= 0:
        return max_active_clusters
    spills_to_two_blocks = (
        mean_tokens_per_expert + 2.5 * math.sqrt(max(0.0, mean_tokens_per_expert))
        > float(token_tile)
    )
    margin = 1 if (spills_to_two_blocks and full_slots >= 3) else 0
    return (full_slots - margin) * fc1_m


def validate_hopper_dispatch_mode(mode: str, *, generate_c: bool, deterministic: bool) -> None:
    """Keep forced Push out of training as well as automatic selection."""
    if mode not in ("pull", "push"):
        raise ValueError("resolved dispatch_mode must be pull or push")
    if mode == "push" and (generate_c or deterministic):
        raise ValueError("push dispatch is inference-only and requires deterministic=False")


@dataclass(frozen=True)
class HopperPushDispatchPolicy:
    """Host-side Push dispatch geometry and communication parameters for Hopper."""
    mma_tiler_mnk: Tuple[int, int, int]
    cluster_shape_mnk: Tuple[int, int, int] = (1, 1, 1)
    sm_reserve: str = "resident"
    data_pushers: int = 2
    sf_pushers: int = 1


def select_hopper_fp8_push_policy(
    workload: Optional[HopperMoeWorkload],
    *,
    scale_mode: str = "blockwise",
    generate_c: bool = False,
    deterministic: bool = False,
) -> Optional[HopperPushDispatchPolicy]:
    """Return Push dispatch parameters for low-density Hopper FP8 inference.

    Base Hopper policy, with wave-aligned group_hint on both Pull and Push:
    - Multi-rank (``world_size > 1``) blockwise inference decode with low token
      density (``mean_tokens_per_expert <= 8`` and ``tokens_per_rank <= 32``)
      uses Plan-A Push + PDL (1-RTT + weight-streaming overlap, small
      1-row TMA gather count of 8 or 16 rows).
    - Per-tensor FP8 has no scale-factor pushers. Wide rows (hidden > 4096)
      with large per-expert weight matrices (hidden * intermediate >= 20M)
      return to Pull's M128 N8 token-pair cluster from 2 tokens onward on both
      H100 and H200 (matching BF16 wide decode); smaller wide N8 rows
      (density <= 4) use Pull from 16 tokens onward. Narrower rows and N16
      batches retain the 32-token bound.
    - Blockwise wide N8 rows use Pull at the high-density decode boundary.
      Short expanding projections on EP4 also use Pull for middle-sized N8
      batches; small batches and N16 retain Push.
    - Larger batches (``mean_tokens_per_expert > 8`` or ``tokens_per_rank > 32``),
      prefill, training, and single-rank workloads return
      ``None`` so the caller keeps Fused Pull.
    """
    if workload is None:
        return None
    normalized_scale = scale_mode.replace("-", "_")
    if normalized_scale not in ("blockwise", "per_tensor"):
        return None
    if generate_c or deterministic:
        return None
    if workload.world_size <= 1 or workload.world_size > 64:
        return None
    if workload.experts_per_rank < 1 or workload.experts_per_rank > 256:
        return None
    if workload.hidden % 128 != 0 or (2 * workload.intermediate) % 256 != 0:
        return None
    mu = workload.mean_tokens_per_expert
    t = workload.tokens_per_rank
    if mu > 8.0 or t > 32:
        return None
    # Reuse the matrix-width and token-tile families of the forward selector.
    # Narrow N8 rows still benefit from Push; wide N8 rows cross over earlier,
    # and very large per-expert weight matrices become HBM-bound against Pull's
    # M128 N8 cluster=(1,2) tile from T>=2 on both H100 and H200.
    if normalized_scale == "per_tensor" and workload.hidden > 4096:
        if workload.hidden * workload.intermediate >= 20_000_000 and t >= 2:
            return None
        if mu <= 4.0 and t >= 16:
            return None
    if normalized_scale == "blockwise":
        if workload.hidden > 4096 and 2.0 < mu <= 4.0 and t >= 32:
            return None
        if (workload.world_size == 4 and short_expanding_projection(workload)
                and t >= 8 and mu <= 4.0):
            return None
    token_tile = 8 if mu <= 4.0 else 16
    sm_reserve = "all" if t <= 2 else "resident"
    if t <= 4:
        data_pushers = 1
    elif t <= 16:
        data_pushers = 2
    else:
        data_pushers = 4
    return HopperPushDispatchPolicy(
        mma_tiler_mnk=(256, token_tile, 128),
        cluster_shape_mnk=(1, 1, 1),
        sm_reserve=sm_reserve,
        data_pushers=data_pushers,
        sf_pushers=1 if normalized_scale == "blockwise" else 0,
    )


def select_hopper_bf16_push_policy(
    workload: Optional[HopperMoeWorkload],
    *,
    generate_c: bool = False,
    deterministic: bool = False,
) -> Optional[HopperPushDispatchPolicy]:
    """Return Push dispatch parameters when Hopper BF16 decode favors Push.

    BF16 carries 2 bytes/element and twice as many K-tiles (K=64 vs FP8 K=128),
    so weight HBM bandwidth and 1-row TMA issue overtake Push earlier than FP8.
    Empirical 8x H200 SXM crossover across representative MoE
    shapes: multi-rank BF16 inference with ``mean_tokens_per_expert <= 1.0``
    and ``tokens_per_rank <= 4`` uses M=256 N=8 K=64 Push + PDL. Wide rows
    (hidden > 4096) keep Push only at one token; larger batches use Pull.
    """
    if (
        workload is None
        or generate_c
        or deterministic
        or workload.world_size <= 1
        or workload.world_size > 64
        or workload.experts_per_rank < 1
        or workload.experts_per_rank > 256
    ):
        return None
    if (workload.hidden * 2) % 128 != 0 or (2 * workload.intermediate) % 256 != 0:
        return None
    if workload.mean_tokens_per_expert > 1.0 or workload.tokens_per_rank > 4:
        return None
    # Wide BF16 rows favor Pull beyond single-token decode in steady state.
    if workload.hidden > 4096 and workload.tokens_per_rank >= 2:
        return None
    return HopperPushDispatchPolicy(
        mma_tiler_mnk=(256, 8, 64),
        cluster_shape_mnk=(1, 1, 1),
        sm_reserve="all" if workload.tokens_per_rank <= 2 else "resident",
        data_pushers=1,
        sf_pushers=0,
    )


def select_hopper_fp4_push_policy(
    workload: Optional[HopperMoeWorkload],
    *,
    weight_format: str = "mxfp4",
    device_name: str = "",
    generate_c: bool = False,
    deterministic: bool = False,
) -> Optional[HopperPushDispatchPolicy]:
    """Return Push dispatch parameters for low-density Hopper FP4xFP8 inference.

    Shared by SM90 MXFP4 and NVFP4 mixed-input Swap-AB MegaMoE kernels
    (``fp8_scale_mode='mxfp4_hybrid'``, 1-row FP8 activation TMA gather +
    4-float32 replicated activation scale push, ``sm_reserve='resident'``).

    Calibrated across EP4 and EP8 on both H100 and H200 against the #10124
    8-rank default tactics and direct-output Pull path:
    - K=128 shapes (when H or I is not divisible by 256): Push wins across
      T<=2 (mu<=1.0) on both EP4 and EP8; T>=4 stays on Pull.
    - K=256 shapes with huge per-expert weights (H*I >= 20M): H100 benefits
      from Push at single-token decode (T<=1); T>=2 and all H200 shapes stay
      on Pull.
    - K=256 shapes with H*I < 20M scale cleanly by ``experts_per_rank``:
      <=16 local experts -> T<=64; <=32 -> T<=8 (mu<=2.0); >32 -> T<=4
      (H100 wide) or T<=1.
    """
    if (
        workload is None
        or generate_c
        or deterministic
        or workload.world_size <= 1
        or workload.world_size > 64
        or workload.experts_per_rank < 1
        or workload.experts_per_rank > 256
    ):
        return None
    fmt = weight_format.lower()
    if fmt not in ("mxfp4", "nvfp4", "int4"):
        raise ValueError(f"Unsupported Hopper FP4 weight_format {weight_format!r}")
    is_int4 = fmt == "int4"
    if workload.hidden % 128 != 0 or (2 * workload.intermediate) % 256 != 0:
        return None
    mu = workload.mean_tokens_per_expert
    t = workload.tokens_per_rank
    can_k256 = (workload.hidden % 256 == 0) and (workload.intermediate % 256 == 0)
    if not can_k256:
        if t > 2 or mu > 1.0:
            return None
        token_tile = 8
        tile_k = 128
    else:
        tile_k = 256
        board = classify_hopper_board(device_name)
        if workload.hidden * workload.intermediate >= 20_000_000:
            if board != "h100" or t > 1 or (is_int4 and workload.world_size < 8):
                return None
            token_tile = 8
        else:
            e_local = workload.experts_per_rank
            if e_local <= 16:
                if t > 64 or mu > 32.0:
                    return None
                token_tile = 8 if mu <= 4.0 else (16 if mu <= 8.0 else 32)
            elif e_local <= 32:
                if is_int4 and workload.world_size < 8:
                    max_t = 1
                elif is_int4 and board != "h100":
                    if workload.hidden > 4096:
                        return None
                    max_t = 4
                else:
                    max_t = 8
                if t > max_t or mu > 2.0:
                    return None
                token_tile = 8
            else:
                max_t = 4 if (workload.hidden > 4096 and board == "h100") else 1
                if t > max_t or mu > 1.0:
                    return None
                token_tile = 8

    if t <= 4:
        data_pushers = 1
    elif t <= 16:
        data_pushers = 2
    else:
        data_pushers = 4
    return HopperPushDispatchPolicy(
        mma_tiler_mnk=(256, token_tile, tile_k),
        cluster_shape_mnk=(1, 1, 1),
        sm_reserve="resident",
        data_pushers=data_pushers,
        sf_pushers=1,
    )


def select_bf16_forward_geometry(
    workload: HopperMoeWorkload,
    *,
    generate_c: bool = False,
    deterministic: bool = False,
) -> HopperForwardGeometry:
    """Select by routed rows per expert and matrix width, with K=64.

    Sparse experts use short swap-AB token tiles. Wide matrices then grow the
    token tile before entering ping-pong. Narrower matrices use cooperative
    Native tiles; their dense regime pairs token CTAs to reuse weights.
    Inference thresholds use local expert density. The newer low-density N8
    training family is limited to verified deterministic EP8 short FFNs;
    other training modes retain their previous geometry.
    """
    mu = workload.mean_tokens_per_expert
    h, i = workload.hidden, workload.intermediate
    if (h <= 1024 and mu <= 24
            and (workload.local_weight_elements <= 24 * 1024**2
                 or (h <= 768 and i < h))):
        # Small working sets and short FFNs favor short independent token
        # tiles. Bound all FC1 tasks from the routed-row count, including
        # expert padding, so this group completes FC1 before entering FC2.
        group = _whole_fc1_group(workload)
        # A single FC1 group avoids interleaving these cache-resident weights
        # with FC2; retain the large-group fast path while bounding skew.
        group = max(1 << 20, 1 << (group - 1).bit_length())
        return _forward_geometry(True, 128, 8, 64, group=group)
    if h <= 1024 and i <= 1024 and mu <= 8:
        group = _whole_fc1_group(workload) if workload.experts_per_rank <= 64 else 264
        return _forward_geometry(True, 128, 8, 64, group=group)
    if (1024 < h <= 2048 and i <= 1024 and mu <= 4
            and workload.experts_per_rank > 32):
        return _forward_geometry(True, 128, 8, 64)
    narrow_training = (
        generate_c and deterministic and workload.world_size == 8
        and h >= 2048 and 4 * i <= h
    )
    if ((not generate_c or narrow_training)
            and h <= 2560 and workload.experts_per_rank >= 64 and mu <= 2.0
            and h % 256 == 0 and (2 * i) % 256 == 0):
        # High-expert-count narrow models benefit from M=256 N=8 K=64 on
        # inference Pull and verified EP8 deterministic training with short FFNs.
        return _forward_geometry(True, 256, 8, 64)
    if (h <= 1024 and 1024 < i <= 2048 and mu <= 12
            and workload.experts_per_rank <= 32):
        return _forward_geometry(True, 128, 16, 64,
                                 group=_whole_fc1_group(workload, 16))
    if mu <= 24:
        if (12 < mu <= 16 and h * i < 1 << 23
                and workload.routed_tokens_per_rank * h >= 1 << 22):
            return _forward_geometry(True, 128, 16, 64)
        if (workload.world_size == 1 and 4 < mu <= 8 and h >= 4096
                and workload.routed_tokens_per_rank <= 2048):
            return _forward_geometry(True, 128, 8, 64)
        return _forward_geometry(
            True, 128, 16 if mu <= 12 else 32, 64,
            (1, 1) if mu <= 4 else (2, 1),
        )
    if (mu <= 32 and h >= 2048 and i > 1024 and h * i < 1 << 23
            and workload.routed_tokens_per_rank >= 1024):
        # A 32-row tile avoids padding to 64 rows. Small per-rank route
        # counts keep Native's fewer task tiles despite the same mean load.
        return _forward_geometry(True, 128, 32, 64)
    if (workload.world_size == 1 and 32 < mu <= 64 and h >= 2048
            and i > 1024 and h * i < 1 << 23):
        return _forward_geometry(False, 64, 128, 64,
                                 pingpong=h > 3072, flag_batch=(1, 1))
    if h <= 1024 and mu >= 4096:
        return _forward_geometry(True, 128, 128, 64, (1, 2),
                                 pingpong=True, tail=True, group=None)
    native_fc1_tiles = (workload.experts_per_rank * ((2 * i + 255) // 256)
                       * ((workload.tokens_per_expert + 63) // 64))
    if (h <= 1024 and workload.local_weight_elements <= 24 * 1024**2
            and mu >= 64 and native_fc1_tiles < 132):
        return _forward_geometry(True, 128, 64, 64)
    if (workload.world_size > 1 and 1024 < h <= 2048 and i <= 1024
            and mu >= 128):
        return _forward_geometry(True, 128, 64 if mu < 1024 else 128, 64)
    if (h >= 2048 and (i > 1024 or h > 2048) and 64 <= mu <= 128
            and (mu == 64 or h * i < 1 << 23)):
        return _forward_geometry(False, 64, 128, 64, (2, 1),
                                 pingpong=True, tail=True)
    if h * i >= 1 << 23 or (h > 2048 and mu > 64):
        if mu <= 48:
            return _forward_geometry(True, 128, 64, 64)
        return _forward_geometry(True, 128, 128, 64, (1, 2),
                                 pingpong=True, tail=True,
                                 group=132 if mu >= 512 else 264)
    if (h <= 2048 and i > 1024 and 64 < mu < 512
            and (mu < 256 or workload.experts_per_rank > 128)):
        return _forward_geometry(False, 64, 128, 64, (2, 1),
                                 pingpong=True, tail=True)
    if mu >= 128:
        return _forward_geometry(False, 64, 256, 64, (2, 1), tail=True)
    return _forward_geometry(False, 64, 256, 64)


def _short_fp8_token_tile(workload: HopperMoeWorkload) -> Optional[int]:
    """Short token tiles for local traffic and wide sparse training GEMMs."""
    mu, routes = workload.mean_tokens_per_expert, workload.routed_tokens_per_rank
    if workload.world_size != 1:
        if workload.hidden > 4096 and 12 < mu <= 24 and routes > 2048:
            return 24
        return 48 if workload.hidden > 4096 and 24 < mu <= 32 else None
    if mu > 32:
        return None
    if mu <= 24:
        if routes <= 2048:
            return 8 if mu <= 8 else 16
        return 16 if routes <= 4096 else 24
    if workload.hidden <= 1024:
        return None
    if workload.hidden <= 4096:
        return None if workload.intermediate <= 512 else 32
    return 48


def select_fp8_forward_geometry(
    workload: HopperMoeWorkload, *, generate_c: bool, deterministic: bool,
    scale_mode: str = "blockwise", max_active_clusters: Optional[int] = None,
) -> HopperForwardGeometry:
    """Per-tensor and blockwise FP8 share expert-density/traffic geometry.

    Native requires enough rows per expert even if the local expert count is
    small. Narrow rows need additional dispatch requests earlier with two or
    more EP ranks. Keep that multi-warp path restricted to deterministic
    training. All token tiles retain the 128-row saved-C alignment contract.
    """
    if scale_mode.replace('-', '_') not in ('blockwise', 'per_tensor'):
        raise ValueError(f"Unknown FP8 scale mode {scale_mode!r}")
    mu = workload.mean_tokens_per_expert
    routes = workload.routed_tokens_per_rank
    h, i, ep = workload.hidden, workload.intermediate, workload.world_size

    def _blockwise_inf_swapab(m: int, n: int, k: int, cga=(1, 1), *, group=264):
        if (
            scale_mode.replace('-', '_') == 'blockwise'
            and not generate_c
            and not deterministic
            and group == 264
        ):
            eff_clusters = (
                max_active_clusters
                if max_active_clusters is not None
                else _HOPPER_REFERENCE_SMS // cga[0]
            )
            group = wave_aligned_swapab_group_hint(
                max_active_clusters=eff_clusters,
                intermediate_gateup=2 * i,
                tile_m=m,
                token_tile=n,
                cluster_m=cga[0],
                experts_per_rank=workload.experts_per_rank,
                mean_tokens_per_expert=mu,
                routed_tokens_per_rank=routes,
            )
        return _forward_geometry(True, m, n, k, cga, group=group)

    if (scale_mode.replace('-', '_') == 'blockwise'
            and not generate_c and not deterministic and ep == 8
            and h == 4096 and 512 <= i <= 1024 and i % 256 == 0
            and (mu >= 4096 or (mu >= 2048 and (i // 256) % 2 == 0))):
        # Keep N104 at this projection width and on complete weight clusters.
        # Wider projections regress with skewed routing; lower densities can
        # also lose to the smaller token tiles selected below.
        # At the lower density an odd weight-cluster count was within noise,
        # so retain the prior geometry until the higher density band.
        return _forward_geometry(True, 256, 104, 128, (2, 1))
    if (scale_mode.replace('-', '_') == 'blockwise'
            and not generate_c and not deterministic and ep in (4, 8)
            and h >= 4096 and i <= 1024 and 16 < mu <= 32):
        # Blockwise Swap-AB N=48 holds 48+48+12=108 FP32 regs/lane (zero spill
        # inside epi_reg_cnt=216/224), whereas N=64 needs 144 regs/lane and spills.
        return _blockwise_inf_swapab(256, 48, 128, (2, 1))
    if (scale_mode.replace('-', '_') == 'blockwise'
            and not generate_c and not deterministic and ep in (4, 8)
            and h == 4096 and i == 1024
            and workload.num_topk == 8
            and workload.experts_per_rank in (32, 64, 128) and mu == 1024):
        # Keep this measured density anchor: adjacent densities can regress.
        # The GPU checks actual counts; skewed/heavy ranks retain 264.
        return _forward_geometry(False, 64, 256, 128, (2, 1), tail=True,
                                 group=264, adaptive_group=True)
    if not generate_c and not deterministic and ep in (4, 8):
        # Inference geometry depends on routed rows per expert and width.
        # Per-tensor scaling also permits shorter FC1 output-channel tiles.
        per_tensor = scale_mode.replace('-', '_') == 'per_tensor'
        if per_tensor and h >= 2048 and mu >= 128:
            # Dense per-tensor rows favor ping-pong. Wide rows amortize
            # dispatch-warp returns; narrower rows retain epilogue stores.
            return _forward_geometry(
                True, 128, 128, 128, (1, 2), pingpong=True, tail=True,
                token_back="reuse_dispatch_warps" if h >= 4096 else "epi_warps",
            )
        if per_tensor and h >= 4096 and mu <= 8:
            # Wide decode rows use N8 with a token-pair cluster.
            return _forward_geometry(True, 128, 8, 128, (1, 2))
        if per_tensor and h < 4096 and 32 <= mu < 128:
            # Narrow rows at moderate density: one M256 N64 task per expert
            # segment; wide rows here keep the native tile below.
            return _forward_geometry(True, 256, 64, 128)
        if not per_tensor and h < 4096 and 32 <= mu < 128:
            # Narrow blockwise rows at moderate density: native N256 without
            # the token-pair cluster.
            return _forward_geometry(False, 64, 256, 128)
        if not per_tensor and ep in (4, 8) and h >= 4096 and 30 <= mu <= 38:
            # Analytical Poisson-tail band around mu=32: N=32 double-reads
            # weights once Poisson jitter exceeds 32, while Non-Swap-AB M=64
            # wastes ~2x WGMMA compute in zero-padded rows. Swap-AB N=48 fits
            # the vast majority of experts in one register-spill-free tile
            # (108 FP32 regs/lane) without 2x zero-padded compute.
            return _blockwise_inf_swapab(256, 48, 128, (2, 1))
        if not per_tensor and ep == 8 and h >= 4096 and mu >= 32:
            # Wide EP8 blockwise rows: native N256 with a 2-CTA token cluster,
            # tail-split pairs and one-wave grouping avoids swap-AB weight
            # re-reads and group_hint=264 overhead at mu >= 64.
            return _forward_geometry(
                False, 64, 256, 128, (2, 1), tail=True, group=None,
            )
        if not per_tensor and ep == 8 and h < 4096 and mu >= 128:
            # Narrow EP8 blockwise rows at high density: native N256 without
            # a cluster and with one-wave grouping avoids cluster/group
            # overhead.
            return _forward_geometry(False, 64, 256, 128, group=None)
    if generate_c and deterministic:
        token_tile = _short_fp8_token_tile(workload)
        if token_tile is not None:
            return _forward_geometry(True, 256, token_tile, 128)
        sparse_limit = (16 if 2048 < h <= 4096
                        and workload.experts_per_rank >= 64 else 12)
        if mu <= sparse_limit:
            if h <= 1024 and workload.local_weight_elements <= 32 * 1024**2:
                return _forward_geometry(
                    True, 256, 8, 128,
                    group=workload.experts_per_rank if h <= 768 else 264,
                    cluster_scale=0.75,
                )
            if mu > 4:
                return _forward_geometry(
                    True, 256, 16, 128,
                    (2, 1) if ((h > 2048 and workload.experts_per_rank <= 128) or
                               (h <= 1024 and h * workload.experts_per_rank >= 16384))
                    else (1, 1),
                    group=64 if (1024 < h <= 2048 and i > 1024 and ep >= 4
                                 and workload.experts_per_rank >= 16) else 264,
                )
        if 16 <= mu <= 64 and 1024 < h <= 2048 and i <= 1024:
            # Keep one dispatch warp while overlapping two pull buffers.
            return _forward_geometry(False, 64, 256, 128, pull_depth=2)
        if (ep > 1
                and workload.experts_per_rank > 128
                and 1024 < h <= 2048 and i > 1024 and 12 < mu < 64):
            if mu <= 32:
                return _forward_geometry(True, 256, 16 if mu <= 16 else 32, 128,
                                         (2, 1))
            return _forward_geometry(False, 64, 256, 128)
    if mu <= 4:
        if h > 2048:
            if (generate_c and deterministic
                    and mu <= (4 if h <= 4096 else 2) and routes * h >= 1 << 20):
                return _forward_geometry(True, 256, 8, 128)
            return _blockwise_inf_swapab(256, 16, 128, (2, 1))
        fc1_tiles = ((2 * i + 255) // 256) * workload.experts_per_rank
        group = (_whole_fc1_group(workload, weight_tile=256)
                 if generate_c and deterministic
                 and h <= 1024 and mu <= 2 and 264 < fc1_tiles <= 528 else 264)
        return _blockwise_inf_swapab(256, 8, 128, group=group)
    if h <= 1024 and i <= 2048:
        multi_dispatch = (generate_c and deterministic and
                          (routes >= 8192 or (ep >= 2 and routes >= 512)))
        if multi_dispatch:
            if 64 <= mu <= 256:
                return _forward_geometry(False, 64, 256, 128, (2, 1),
                                         tail=True, warps=4)
            return _forward_geometry(False, 64, 256, 128, (1, 2), warps=4)
        return _forward_geometry(False, 64, 256, 128)
    if mu >= 2048:
        # Dense wide outputs pair token CTAs; narrower outputs pair weight CTAs.
        wide_output = h > 2048
        return _forward_geometry(
            False, 64, 256, 128, (2, 1) if wide_output else
            (2, 1) if mu >= 4096 else (1, 2),
            tail=wide_output, group=None,
        )
    if mu >= 64 or routes > 2048:
        if h <= 2048 and routes <= 2048:
            return _forward_geometry(False, 64, 256, 128)
        pull_depth = 2 if (
            generate_c and deterministic
            and ep > 1 and 1024 < h <= 2048 and 1024 < i <= 2048
            and 128 <= mu <= 512
        ) else 1
        return _forward_geometry(False, 64, 256, 128, (2, 1), tail=True,
                                 pull_depth=pull_depth)
    if workload.experts_per_rank <= 128:
        return _blockwise_inf_swapab(256, 32, 128, (2, 1))
    return _blockwise_inf_swapab(256, 16, 128)


@dataclass(frozen=True)
class HopperBackwardGeometry:
    """dgrad geometry; tokens occupy M in both backward projections."""
    tile_m: int
    tile_n: int
    cluster_m: int
    pingpong: bool = False
    tail_split_pairs: bool = False
    token_fast: str = ""
    group_hint: Optional[int] = None
    dispatch_warps: int = 1

    def __post_init__(self):
        if self.tile_m not in (64, 128) or self.tile_n not in (128, 256):
            raise ValueError("unsupported backward tile")
        if self.cluster_m not in (1, 2):
            raise ValueError("backward token cluster must be 1 or 2")
        if self.pingpong and (self.tile_m != 64 or self.tile_n != 128):
            raise ValueError("backward ping-pong requires M64N128")
        if self.tail_split_pairs and (self.cluster_m != 2 or self.token_fast):
            raise ValueError("tail split requires cluster 2 and excludes token-fast")
        if self.dispatch_warps not in (1, 2, 4):
            raise ValueError("backward dispatch needs 1, 2 or 4 warps")

    @property
    def schedule(self) -> str:
        return "cooperative" if self.tile_n == 256 else "pingpong" if self.pingpong else "basic"


@dataclass(frozen=True)
class HopperWgradGeometry:
    """Weight-gradient geometry; routed tokens are the reduction K axis."""
    tile_n: int
    consumer_warpgroups: int = 2
    num_ab_stages: Optional[int] = None

    def __post_init__(self):
        if self.tile_n not in (128, 256) or self.consumer_warpgroups not in (1, 2):
            raise ValueError("unsupported weight-gradient tile / warpgroup count")
        if self.num_ab_stages is not None and self.num_ab_stages < 2:
            raise ValueError("weight gradients require at least two AB stages")


def select_bf16_backward_geometry(
    workload: HopperMoeWorkload, *, allow_dispatch_parallelism: bool = False,
) -> HopperBackwardGeometry:
    """Start from the measured wide-matrix dgrad rule, without token buckets.

    Cooperative N256 needs both output widths on its tile grid. Wide
    experts grow M after 64 rows; short hidden reductions cannot amortize
    the larger accumulator and favor basic N128 with M64 instead.
    """
    cooperative = workload.hidden % 256 == 0 and workload.intermediate % 256 == 0
    mu = workload.mean_tokens_per_expert
    narrow = workload.hidden <= 1024 and workload.intermediate <= 2048
    if (allow_dispatch_parallelism and cooperative and narrow and workload.world_size > 1
            and mu >= 1024 and workload.routed_tokens_per_rank >= 1 << 17):
        # Extra dispatch warps need a short accumulator. M128 cooperative
        # loses badly with the smaller consumer register budget; M64 basic
        # also preserves wgrad throughput across local expert counts.
        return HopperBackwardGeometry(64, 128, 2, tail_split_pairs=True, dispatch_warps=4)
    dense_narrow = mu >= 256 * workload.world_size
    use_cooperative = cooperative and (
        not narrow or dense_narrow or (workload.experts_per_rank >= 128 and 8 < mu <= 64)
    )
    pair_tokens = mu > 32 or not narrow or use_cooperative
    return HopperBackwardGeometry(
        tile_m=128 if cooperative and ((not narrow and mu > 64) or dense_narrow) else 64,
        tile_n=256 if use_cooperative else 128,
        cluster_m=2 if pair_tokens else 1, tail_split_pairs=pair_tokens,
    )


def select_fp8_backward_geometry(workload: HopperMoeWorkload) -> HopperBackwardGeometry:
    """FP8 dgrad keeps its 128-K scale block; schedule uses expert density."""
    mu = workload.mean_tokens_per_expert
    if mu <= 32:
        return HopperBackwardGeometry(64, 128, 2, tail_split_pairs=True)
    cache_resident_tail = (mu > 128 and workload.local_weight_elements <= 48 * 1024**2)
    if 64 < mu <= 256 and (workload.hidden > 1024 or cache_resident_tail):
        return HopperBackwardGeometry(64, 128, 2, pingpong=True,
                                      tail_split_pairs=True, group_hint=1 << 20)
    cooperative = workload.hidden % 256 == 0 and workload.intermediate % 256 == 0
    return HopperBackwardGeometry(64, 256 if cooperative else 128, 2,
                                  pingpong=not cooperative, tail_split_pairs=True)


def select_hopper_wgrad_geometry(
    workload: HopperMoeWorkload, output_rows: int, output_cols: int,
    *, precision: str,
) -> HopperWgradGeometry:
    """Separate weight-gradient policy from dgrad and its M-token tiling.

    FP8 promotion needs two accumulator fragments and fixes N128. The
    transitional BF16-from-FP8 path retains its existing N128 geometry.
    """
    if precision not in ("bf16", "fp8", "bf16_from_fp8"):
        raise ValueError(f"Unknown wgrad precision {precision!r}")
    if output_rows <= 0 or output_cols <= 0 or output_rows % 8 or output_cols % 8:
        raise ValueError("wgrad output extents must be positive multiples of 8")
    if precision == "fp8":
        return HopperWgradGeometry(128, num_ab_stages=3)
    if (precision == "bf16" and workload.hidden <= 1024 and workload.intermediate <= 2048
            and workload.experts_per_rank >= 128 and 1 <= workload.mean_tokens_per_expert <= 4):
        return HopperWgradGeometry(128, num_ab_stages=2)
    if (precision == "bf16" and workload.hidden <= 1024 and workload.intermediate <= 2048
            and workload.world_size > 1 and workload.mean_tokens_per_expert >= 1024
            and workload.routed_tokens_per_rank >= 1 << 17 and output_cols % 256 == 0):
        return HopperWgradGeometry(256, num_ab_stages=3)
    return HopperWgradGeometry(256 if precision == "bf16" and output_cols % 256 == 0 else 128)


def _dense_narrow_fp8_dispatch(workload: HopperMoeWorkload) -> bool:
    """Enough cross-rank short-row traffic to amortize deeper pull buffers."""
    return (workload.world_size > 1 and workload.hidden <= 1024
            and workload.intermediate <= 2048 and workload.experts_per_rank <= 64
            and workload.routed_tokens_per_rank >= 1 << 17
            and workload.mean_tokens_per_expert >= 2048)


def select_fp8_training_pull_depth(workload: HopperMoeWorkload) -> Optional[int]:
    if not _dense_narrow_fp8_dispatch(workload):
        return None
    mu = workload.mean_tokens_per_expert
    if mu < 4096 or mu >= 8192:
        return 8
    return 2 if workload.experts_per_rank >= 64 else 4


def select_fp8_training_dispatch_warps(workload: HopperMoeWorkload) -> int:
    """Serial-pull fallback; deep pulls themselves always use one warp."""
    if not _dense_narrow_fp8_dispatch(workload):
        return 1
    mu = workload.mean_tokens_per_expert
    return 2 if mu < 4096 or mu >= 8192 else 1


def select_bf16_dispatch_warps(
    workload: HopperMoeWorkload, *, device_name: str, default: int = 1,
) -> int:
    """Parallelize receive-side row quantization for dense, low-intensity training.

    Intermediate is the single FFN branch width. The original FP8 wire policy
    does not use this selector; manual warp/depth overrides stay authoritative.
    """
    if (any(board in device_name for board in ("H100", "H200")) and workload.world_size == 8
            and workload.hidden >= 2048
            and 4 * workload.intermediate <= workload.hidden
            and workload.mean_tokens_per_expert >= 128):
        return 4
    return default
