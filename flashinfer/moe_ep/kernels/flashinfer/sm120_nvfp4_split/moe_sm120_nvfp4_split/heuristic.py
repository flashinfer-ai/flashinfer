"""Pure candidate-based SM120 selector. No CUDA calls, routing reads or env state.

Legality, numerical eligibility and performance estimates are separate layers.
Only implemented local EP4 variants are costed. Other topologies use the frozen
compatibility selector until independently qualified. Estimates are not counters.
"""

from __future__ import annotations
from dataclasses import dataclass, replace, asdict
from functools import lru_cache
from copy import deepcopy
import math
from typing import Optional, Tuple
from .candidate_catalog import ALL_PROFILES, CATALOG_VERSION
from .legacy_heuristic import (
    MegaMoEHeuristicInput,
    MegaMoEHeuristicOverrides as _LegacyOverrides,
    MegaMoEKernelConfig as _LegacyConfig,
    _scale_sm_partition,
    select_megamoe_config as _legacy,
)


@dataclass(frozen=True)
class MegaMoEHeuristicOverrides(_LegacyOverrides):
    k1_compact_tokens: Optional[bool] = None
    k2_compact_tokens: Optional[bool] = None
    k1_stages: Optional[int] = None
    # Residency knobs (None keeps the selected value).
    k1_ctas_per_sm: Optional[int] = None
    k2_launch_factor: Optional[int] = None
    # K tiles ahead for the K1/K2 weight-producer L2 prefetch (0 = off).
    weight_prefetch_ahead: Optional[int] = None
    # p2p_split forwarder CTAs per cross source (1, 2 or 4).
    xnuma_fsplit: Optional[int] = None


# Largest expected rows per expert at which two resident CTAs of one kernel
# per SM (k1_ctas_per_sm=2, k2_launch_factor=2) are qualified; at 64 rows per
# expert the W4A8 port produced intermittent wrong rows.
RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT = 32.0
_KNOB_FIELDS = ("k1_ctas_per_sm", "k2_launch_factor", "weight_prefetch_ahead", "xnuma_fsplit")
_KNOB_DEFAULTS = {"k1_ctas_per_sm": 1, "k2_launch_factor": 1, "weight_prefetch_ahead": 0, "xnuma_fsplit": 2}
# Transport overlay knobs: resolved after every selection layer by
# ``select_transport_overlay`` (explicit value > tuned-table knob > default) and
# invisible to the policy records while at their defaults.
_OVERLAY_DEFAULTS = {"k1_t0_prefetch": 0, "push_dispatch": False, "xnuma_pack": False, "xnuma_chunks": 0}

# Packed p2p_split dispatch (``XnumaLayout.pack``): each source sends a cross
# owner only the rows routed to it (staged in token order, plus a token ->
# row map) instead of its whole input span. The span puts are NIC-bandwidth
# bound (EP16: 12 network peers per rank), while only 1 - (1 - 1/ep)^topk of
# the tokens reach a given owner. Staging costs the sender (which precedes
# K1) a few us, so small calls keep the span put (NVFP4 rows are half the
# MXFP8 bytes, so the span put is cheaper and the crossover later than W4A8's
# 32). EP16 ABBA, packed vs span put: DSv4.1 T32/64/128/256 -0.3/-1.8/-6.2/
# -8.8 %, GLM5.3 +1.1/-2.0/-5.6/-6.7 %. Minimum tokens per rank per EP size;
# EP sizes not listed never pack.
XNUMA_PACK_MIN_TOKENS = {16: 64}


def select_xnuma_pack(tokens_per_rank: int, expert_parallel_size: int) -> bool:
    """Default packed p2p_split dispatch for a call size and EP size."""
    lo = XNUMA_PACK_MIN_TOKENS.get(int(expert_parallel_size))
    return lo is not None and int(tokens_per_rank) >= lo


# Chunked p2p_split dispatch (``XnumaLayout.chunks``, "scheme A", port of the
# W4A8 646d199a): the record (+ token -> packed-row map, scales and weights)
# is put first with its own commit, so K1's dispatch barrier no longer waits
# for the activation rows; those follow in ``chunks`` puts ordered by
# owner-local expert (only the rows routed to the owner), one commit per
# chunk, and K1's pull waits for the chunk of each cross row it reads. It
# replaces pack. Unlike W4A8 the NVFP4 decode head is not the cross dispatch
# (half the row bytes; K1 also waits for the whole sender kernel, which the
# chunk CTAs lengthen), so it is on only where the ABBA gate passed on the
# 110-SM device: (EP, (hidden, intermediate, top-k, experts)) -> gated
# anchors (tokens per rank). A call takes the decision of its nearest measured
# anchor (XNUMA_CHUNKS_MEASURED, log distance); calls above twice the largest
# measured anchor were not measured and stay off. Chunks per owner: G.
# EP8 (seeds 9341 + 6197): dsv41 T512 -2.16 % (bal -3.18, pl -1.13); off: dsv41
# T16/T64/T128 +0.14/+0.15/-0.14 %, glm53 T16/T64/T128 +0.12/+0.21/+0.48 %.
# EP16 (G = 4 vs span at T16 / pack from T64; seed 9341, + 6197 where
# borderline): dsv41 T16/T64/T128 +2.28/+1.58/+0.18 %, glm53 T16 +3.09 %, T64
# -0.46 %, T128 -0.43 % -> off.
XNUMA_CHUNKS_G = {8: 8, 16: 4}
XNUMA_CHUNKS_MEASURED = {8: (16, 64, 128, 512), 16: (16, 64, 128)}
XNUMA_CHUNKS_ANCHORS: dict = {
    (8, (5120, 4608, 6, 384)): (512,),
}
XNUMA_CHUNKS_NUM_SMS = 110


def _nearest_anchor(tokens_per_rank: int, measured) -> Optional[int]:
    import math

    t = int(tokens_per_rank)
    if t <= 0 or not measured or t > 2 * max(measured):
        return None
    # ties (geometric midpoint) go to the larger anchor
    return min(measured, key=lambda a: (round(abs(math.log(t) - math.log(a)), 9), -a))


def select_xnuma_chunks(tokens_per_rank: int, expert_parallel_size: int, n_cross: int,
                        experts_per_rank: int, signature=None,
                        num_sms: int = XNUMA_CHUNKS_NUM_SMS) -> int:
    """Default chunk count of the chunked p2p_split dispatch (0 = off).

    ``signature`` = (hidden, intermediate per TP rank, top-k, total experts)."""
    from .transport.xnuma_layout import max_chunks

    ep = int(expert_parallel_size)
    if (signature is None or int(num_sms) != XNUMA_CHUNKS_NUM_SMS or int(n_cross) <= 0
            or ep not in XNUMA_CHUNKS_G):
        return 0
    anchor = _nearest_anchor(tokens_per_rank, XNUMA_CHUNKS_MEASURED.get(ep, ()))
    if anchor is None or anchor not in XNUMA_CHUNKS_ANCHORS.get((ep, tuple(int(v) for v in signature)), ()):
        return 0
    return min(XNUMA_CHUNKS_G[ep], max_chunks(n_cross, experts_per_rank))


# Forwarder-side owner combine (``XnumaLayout.ocomb``, port of the W4A8
# 8098cc36 / 51c5e066): the p2p_split forwarder returns one BF16 partial per
# (token, owner) to a cross-NUMA source instead of one row per route; K3 sums
# owner partials in ascending owner order (owner_bf16 numerical contract
# only). (EP, (hidden, intermediate, top-k, experts)) -> decode anchors where
# the ABBA gate passed on the 110-SM device (geomean over balanced/power_law
# < -0.5 % vs the incumbent, no route > +0.5 % vs owner combine off); a call
# takes the decision of its nearest measured anchor (16 | 64 | 128 tokens per
# rank, windows below); larger calls were not measured and stay off.
# EP8 (seeds 9341 + 6197): dsv41 T128 -0.74 %, glm53 T64 -1.76 %, T128 -2.91 %;
# off: dsv41 T16 +0.35 %, T64 +0.31 % (balanced +0.66 % vs off), glm53 T16
# +0.40 %. EP16 (seed 9341, clear margins): glm53 T64 -3.12 %, T128 -3.43 %;
# off: dsv41 T16 -0.35 % (balanced +0.55 % vs off), T64 +0.22 %, T128 -0.09 %,
# glm53 T16 +0.56 %.
XNUMA_OWNER_COMBINE_ANCHORS = {
    (8, (5120, 4608, 6, 384)): (128,),
    (8, (4096, 4096, 8, 288)): (64, 128),
    (16, (4096, 4096, 8, 288)): (64, 128),
}
XNUMA_OWNER_COMBINE_WINDOWS = {16: (1, 31), 64: (32, 90), 128: (91, 128)}
XNUMA_OWNER_COMBINE_NUM_SMS = 110


def select_xnuma_owner_combine(
    tokens_per_rank: int,
    expert_parallel_size: int,
    signature=None,
    num_sms: int = XNUMA_OWNER_COMBINE_NUM_SMS,
) -> bool:
    """Default forwarder-side owner combine for a p2p_split call (owner_bf16).

    ``signature`` = (hidden, intermediate per TP rank, top-k, total experts)."""
    if signature is None or int(num_sms) != XNUMA_OWNER_COMBINE_NUM_SMS:
        return False
    anchors = XNUMA_OWNER_COMBINE_ANCHORS.get(
        (int(expert_parallel_size), tuple(int(v) for v in signature)), ())
    t = int(tokens_per_rank)
    return any(
        XNUMA_OWNER_COMBINE_WINDOWS[a][0] <= t <= XNUMA_OWNER_COMBINE_WINDOWS[a][1]
        for a in anchors
    )


def xnuma_cross_peers(shape) -> int:
    """Network (cross P2P domain) peers of a p2p_split rank: EP minus the real
    P2P domain size attached by ``tuned_table.with_ep_layout`` (0 if unknown
    or one domain)."""
    domain = int(getattr(shape, "ep_p2p_domain_size", 0) or 0)
    ep = int(shape.expert_parallel_size)
    return ep - domain if 0 < domain < ep else 0

# Push dispatch (``MegaMoEKernelConfig.push_dispatch``): each source writes the
# rows routed to a same-NUMA peer into a local shadow on that peer, so K1 pulls
# from local memory instead of issuing PCIe P2P reads. Costs one input span per
# EP rank of symmetric memory. On by default on one host (EP <= 8) up to this
# many tokens per rank, where it enables the t=0 FC1 prefetch (static K1 queue
# order); alone it is within +-1 % (NVFP4 rows are half the MXFP8 bytes), with
# the prefetch and the decode front path DSv4.1/GLM5.3 EP4/EP8 T16-64 gain up
# to 1.6/4.0 %. Above 64 tokens it measured neutral (T96) to +1.4 % (T128). At
# EP16 it measured mixed (DSv4.1 T32 -1.7 %, GLM5.3 T32/T64 +1.2/+1.3 %), so
# EP16 uses it only where a table anchor sets it.
PUSH_DISPATCH_MAX_TOKENS = 64
PUSH_DISPATCH_MAX_EP = 8

# t=0 FC1 weight prefetch (``MegaMoEKernelConfig.k1_t0_prefetch``), in K tiles
# of the K1 MMA tile; values above the K extent prefetch the whole tile. The
# default prefetches each K1 CTA's whole expected first weight tile (and its
# scales) for decode calls on one host (EP <= 8) with the p2p_direct kernel
# transport (p2p_direct or p2p_split) and the K1 ready queue.
K1_T0_PREFETCH_MAX_K_TILES = 64
K1_T0_PREFETCH_DEFAULT_K_TILES = K1_T0_PREFETCH_MAX_K_TILES
K1_T0_PREFETCH_MAX_EP = 8


@dataclass(frozen=True)
class MegaMoEKernelConfig(_LegacyConfig):
    k1_compact_tokens: bool = False
    k2_compact_tokens: bool = False
    # None only on compatibility fallback: preserve its previous kernel resolver.
    k1_stages: Optional[int] = None
    # Two K1 CTAs per K1 SM (natural registers, occupancy 2, one dispatch
    # warp); the K1 grid doubles on the same Green partition.
    k1_ctas_per_sm: int = 1
    # Multiplier on the 8-warp K2 launch grid (2 = two CTAs per K2 SM).
    k2_launch_factor: int = 1
    # K tiles ahead for the K1/K2 weight-producer L2 prefetch (0 = off).
    weight_prefetch_ahead: int = 0
    # p2p_split forwarder CTAs per cross source (experts split by id modulo).
    xnuma_fsplit: int = 2
    # t=0 FC1 weight prefetch: K1 ready-queue positions become static
    # (expert-major order of the dispatched (expert, token-tile) blocks instead
    # of publish order), and at K1 entry each K1 CTA prefetches into L2 the
    # first ``k1_t0_prefetch`` K tiles of the weight tile its first claimed
    # queue position is expected to hold (0 = off: dynamic publish order).
    k1_t0_prefetch: int = 0
    # Sources push the routed input rows into same-NUMA owners' local shadows
    # (p2p_direct kernel transport only; the caller allocates the shadows).
    push_dispatch: bool = False
    # p2p_split: send each cross-NUMA owner only its routed rows (packed
    # dispatch) instead of the whole input span (no effect on other backends).
    xnuma_pack: bool = False
    # p2p_split chunked dispatch: record first, then the routed rows in this
    # many owner-expert-ordered chunks with one commit each (0 = off; replaces
    # xnuma_pack; no effect on other backends).
    xnuma_chunks: int = 0

    def __post_init__(self):
        parent = getattr(_LegacyConfig, "__post_init__", None)
        if parent is not None:
            parent(self)
        if self.k1_ctas_per_sm not in (1, 2):
            raise ValueError("k1_ctas_per_sm must be 1 or 2")
        if self.k2_launch_factor not in (1, 2):
            raise ValueError("k2_launch_factor must be 1 or 2")
        if self.weight_prefetch_ahead not in (0, 4, 8):
            raise ValueError("weight_prefetch_ahead must be 0, 4 or 8")
        if self.xnuma_fsplit not in (1, 2, 4):
            raise ValueError("xnuma_fsplit must be 1, 2 or 4")
        if not 0 <= self.xnuma_chunks <= 16:
            raise ValueError("xnuma_chunks must be 0..16")
        if not 0 <= self.k1_t0_prefetch <= K1_T0_PREFETCH_MAX_K_TILES:
            raise ValueError(f"k1_t0_prefetch must be 0..{K1_T0_PREFETCH_MAX_K_TILES} K tiles")
        if self.k1_ctas_per_sm == 2 and self.dispatch_warps != 1:
            raise ValueError("k1_ctas_per_sm=2 needs one dispatch warp")
        if self.k2_launch_factor == 2 and (self.k2_warps == 12 or self.k2_tile[1] > 32):
            # Two CTAs must be co-resident: the persistent K2 grid deadlocks
            # if the second cannot launch (N64/N128 tiles, 12-warp K2).
            raise ValueError("k2_launch_factor=2 needs the 8-warp K2 with tile N <= 32")
        if (self.k1_ctas_per_sm == 2 or self.k2_launch_factor == 2) and (
                self.expected_rows_per_expert > RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT):
            raise ValueError(
                "k1_ctas_per_sm=2 / k2_launch_factor=2 are qualified only up to "
                f"{RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT} expected rows per expert")

    def with_overrides(self, overrides):
        # Applying an idempotent backend override must preserve this config.
        # Backend changes need shape/topology and go through the selector.
        return _apply_overrides(self, overrides)


MODEL_VERSION = "candidate-v15-abi27-large-joint-unaccepted"
NUMERICAL_CONTRACTS = ("ordinary_topk", "owner_bf16")
# Default contract: owner-rank BF16 partial sums are allowed, so rank-local
# combine (RLC) can be selected without an explicit opt-in. Callers that need
# the per-slot top-k reduction pass numerical_contract="ordinary_topk".
DEFAULT_NUMERICAL_CONTRACT = "owner_bf16"



@dataclass(frozen=True)
class CandidateFeatures:
    """Per-rank work estimates, not measured traffic or hardware counters.

    Useful work uses unpadded routes; padded work and weight requests follow
    tile counts. Wave counts divide tile tasks by resident worker CTAs. Byte
    estimates include NVFP4 payload and scales and are expressed in bytes.
    """

    useful_fc1_flops: float
    useful_fc2_flops: float
    padded_fc1_flops: float
    padded_fc2_flops: float
    fc1_weight_request_bytes: float
    fc2_weight_request_bytes: float
    unique_weight_bytes: float
    fc1_tiles: float
    fc2_tiles: float
    k1_ctas: int
    k2_ctas: int
    k1_waves: float
    k2_waves: float
    ready_token_n: int
    ready_blocks: float
    descriptors: float
    ready_fanout: float
    descriptor_k_steps: int
    grain_relative_to_worker_work: float
    dispatch_bytes: float
    cache_saved_bytes: float
    token_back_bytes: float
    metadata_bytes: float
    owner_probability: float
    k1_smem_estimate: int
    k2_smem_estimate: int
    k1_threads: int
    k2_threads: int
    reducer: str


@dataclass(frozen=True)
class Cost:
    """Predicted full-call costs in microseconds (including K3).

    Components feed the calibrated overlap model; they are not disjoint
    hardware phase timings and should not be summed again by callers.
    """

    total_us: float
    producer_us: float
    consumer_us: float
    dispatch_us: float
    tail_us: float
    k3_us: float
    queue_us: float


@dataclass(frozen=True)
class Candidate:
    config: MegaMoEKernelConfig
    features: CandidateFeatures
    cost: Cost
    resource_evidence: str = (
        "analytic SMEM budget; constructor/codegen required for qualification"
    )


@lru_cache(maxsize=512)
def _expected_tiles(mu: float, n: int) -> float:
    """Poisson expected ceil(X/n), with bounded normal approximation at large mu.

    This models unknown routing only; it is explicitly not observed expert counts.
    """
    if mu < 128:
        probability = math.exp(-mu)
        out = 0.0
        limit = int(mu + 14 * math.sqrt(mu + 1) + 64)
        for x in range(1, limit + 1):
            probability *= mu / x
            out += ((x + n - 1) // n) * probability
        return out
    sigma = math.sqrt(mu)
    lo = max(0, int((mu - 10 * sigma) // n))
    hi = int((mu + 10 * sigma) // n) + 2
    return float(lo) + sum(
        0.5 * math.erfc((j * n + 0.5 - mu) / (math.sqrt(2) * sigma))
        for j in range(lo, hi)
    )


def _validate_counts(shape, counts):
    if counts is None:
        return
    if not isinstance(counts, tuple) or len(counts) != shape.num_total_experts:
        raise ValueError(
            "host_expert_counts must be an already-host tuple with one count per global expert"
        )
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("expert counts must be nonnegative integers")
    if (
        sum(counts)
        != shape.tokens_per_rank * shape.expert_parallel_size * shape.num_topk
    ):
        raise ValueError("expert counts do not match EP route volume")


def _tiles(shape, n, counts=None):
    if counts is not None:
        # Worst owner workload, not a GPU->CPU query and not an average hiding skew.
        e = shape.num_total_experts // shape.expert_parallel_size
        return float(
            max(
                sum((x + n - 1) // n for x in counts[j : j + e])
                for j in range(0, len(counts), e)
            )
        )
    return (
        shape.num_total_experts
        / shape.expert_parallel_size
        * _expected_tiles(shape.expected_rows_per_expert, n)
    )


def derive_features(shape, c, host_expert_counts=None):
    n1, n2 = c.k1_tile[1], c.k2_tile[1]
    t1, t2 = _tiles(shape, n1, host_expert_counts), _tiles(
        shape, n2, host_expert_counts
    )
    ready = max(n1, n2, 128 if (c.k2_warps == 12 and c.k2_tile[1] == 16) else 0)
    blocks = _tiles(shape, ready, host_expert_counts)
    htiles = (shape.hidden + c.k2_tile[0] - 1) // c.k2_tile[0]
    ksteps = (shape.intermediate // 2 + 127) // 128
    descriptors = t2 * ((htiles + c.ready_queue_bundle - 1) // c.ready_queue_bundle)
    fanout = descriptors / max(blocks, 1e-30)
    c1 = c.k1_sms
    c2 = c.k2_sms * (2 if (c.k2_warps == 12 and c.k2_tile[1] == 16) else 1)
    rows = shape.tokens_per_rank * shape.num_topk
    h, i = shape.hidden, shape.intermediate
    owner_p = 1 - shape.probability_one_owner_is_untouched
    row_bytes = (h + 1) // 2 + (h + 15) // 16 + 4
    remote_rows = shape.expected_remote_route_rows
    cache_saved = (
        shape.expected_dispatch_rank_cache_saved_bytes if c.dispatch_rank_cache else 0.0
    )
    dispatch = max(0.0, remote_rows * row_bytes - cache_saved)
    return_rows = (
        shape.tokens_per_rank * (shape.expert_parallel_size - 1) * owner_p
        if c.rank_local_combine
        else remote_rows
    )
    metadata = shape.tokens_per_rank * shape.num_topk * 8

    # SM120 TMA layouts have128-row scale padding and128-byte data granularity.
    # These are conservative screening estimates; actual layouts remain authoritative.
    def smem(n, stage, dispatch):
        m = c.k1_tile[0] if dispatch else c.k2_tile[0]
        stage_bytes = m * 128 // 2 + n * 128 // 2 + 2 * 128 * 128 // 16
        # Match kernel budget: base1024, four packed activation pull rows,
        # aligned barriers32+128, and FC1 reduction/packed-store epilogue.
        fixed = 1024 + (
            32
            + ((4 * ((shape.hidden + 1) // 2) + 127) // 128) * 128
            + 128
            + 16 * (m // 2) * 4
            + n * (m // 4)
            + (n * (m // 2) * 4 if m == 128 else 0)
            if dispatch
            else 0
        )
        return stage * stage_bytes + fixed

    work = t2 * htiles * ksteps
    return CandidateFeatures(
        2 * rows * h * i,
        rows * h * i,
        2 * t1 * n1 * h * i,
        t2 * n2 * h * i,
        t1 * h * i * 9 / 16,
        t2 * h * i * 9 / 32,
        _tiles(
            shape,
            shape.tokens_per_rank * shape.expert_parallel_size * shape.num_topk + 1,
            host_expert_counts,
        )
        * h
        * i
        * 27
        / 32,
        t1,
        t2,
        c1,
        c2,
        t1 * ((i + c.k1_tile[0] - 1) // c.k1_tile[0]) / c1,
        t2 * htiles / c2,
        ready,
        blocks,
        descriptors,
        fanout,
        ksteps,
        min(c.ready_queue_bundle, htiles) * ksteps / max(work / c2, 1.0),
        dispatch,
        cache_saved,
        return_rows * h * 2,
        metadata,
        owner_p,
        smem(n1, c.k1_stages or 2, True),
        smem(n2, c.k2_stages, False),
        512 if c.k1_tile[0] == 128 else 384,
        352 if (c.k2_warps == 12 and c.k2_tile[1] == 16) else 384 if c.k2_tile[0] == 128 else 256,
        (
            "owner_vector"
            if c.rank_local_combine and h % 2048 == 0 and shape.num_topk <= 8
            else "owner_scalar" if c.rank_local_combine else "ordinary_topk"
        ),
    )


def legality_errors(shape, c):
    """Kernel/layout/progress constraints only; no performance or BF16 policy."""
    errors = []
    for label in ("k1", "k2"):
        flag = getattr(c, label + "_compact_tokens")
        if type(flag) is not bool:
            errors.append(label + " compact token flag must be bool")
        if flag and getattr(c, label + "_tile")[1] != 128:
            errors.append(label + " compact token path requires an N128 task")
    if c.k2_compact_tokens and (c.k2_warps != 8 or c.k2_tail_reclaim):
        errors.append("compact K2 requires qualified 8-warp non-tail path")
    if shape.hidden % 32 or shape.intermediate % 64:
        errors.append("NVFP4 alignment requires H%32=0,I%64=0")
    for name, tile in (("K1", c.k1_tile), ("K2", c.k2_tile)):
        if (tile[0] != 64 or tile[1] not in (16, 32, 64, 128) or tile[2] != 128) and tile not in ((128, 16, 128), (128, 32, 128)):
            errors.append(name + " tile outside implemented candidate catalog")
    if c.k1_tile[0] == 128 or c.k2_tile[0] == 128:
        ep4_k1_only = (1 <= shape.tokens_per_rank <= 32768 and shape.expert_parallel_size == 4
                    and shape.hidden == shape.intermediate == 4096
                    and (shape.num_total_experts, shape.num_topk) in ((256, 6), (288, 8))
                    and c.k1_tile == (128, 16, 128) and c.k2_tile == (64, 16, 128)
                    and c.k2_warps == 12 and c.dispatch_warps == 1
                    and c.k2_tail_reclaim and not c.rank_local_combine
                    and (c.k1_sms, c.k2_sms, c.tx_sms, c.rx_sms) == (80, 30, 0, 0)
                    and c.comm_backend == c.kernel_comm_backend == "p2p_direct"
                    and not c.k1_compact_tokens and not c.k2_compact_tokens
                    and c.token_back_mode == "epi_warps"
                    and not c.dispatch_compute_overlap and c.dispatch_rank_cache
                    and c.k1_ready_queue and c.k2_ready_queue
                    and c.k2_natural_regs and c.k2_min_blocks_per_sm == 2
                    and c.k1_stages == 3 and c.k2_stages == 2)
        ep4_k2_m128 = (1 <= shape.tokens_per_rank <= 32768 and shape.expert_parallel_size == 4
                    and shape.hidden == shape.intermediate == 4096
                    and (shape.num_total_experts, shape.num_topk) in ((256, 6), (288, 8))
                    and c.k1_tile == (128, 16, 128) and c.k2_tile == (128, 16, 128)
                    and c.k2_warps == 12 and c.dispatch_warps == 1
                    and c.k2_tail_reclaim and not c.rank_local_combine
                    and (c.k1_sms, c.k2_sms, c.tx_sms, c.rx_sms) == (80, 30, 0, 0)
                    and c.comm_backend == c.kernel_comm_backend == "p2p_direct"
                    and not c.k1_compact_tokens and not c.k2_compact_tokens
                    and c.token_back_mode == "epi_warps"
                    and not c.dispatch_compute_overlap and c.dispatch_rank_cache
                    and c.k1_ready_queue and c.k2_ready_queue
                    and c.k2_natural_regs and c.k2_min_blocks_per_sm == 2
                    and c.k1_stages == 3 and c.k2_stages == 2
                    and c.ready_queue_bundle == 1)
        if not ep4_k1_only and not ep4_k2_m128 and not (1 <= shape.tokens_per_rank <= 32768 and shape.expert_parallel_size == 8
                and shape.hidden % 128 == shape.intermediate % 128 == 0
                and c.k1_tile == c.k2_tile == (128, 32, 128)
                and c.k2_warps == 12 and not c.k2_tail_reclaim):
            errors.append("experimental M128 requires supported model/topology and paired geometry")
    if c.k1_stages not in (None, 1, 2, 3, 4, 5):
        errors.append("K1 stage count exceeds implemented1..5 bound")
    if c.k2_stages not in (1, 2, 3, 4, 5):
        errors.append("K2 stage count exceeds implemented1..5 bound")
    if c.k2_warps not in (8, 12):
        errors.append("K2 warp mode unsupported")
    if (c.k2_warps == 12 and c.k2_tile[0] == 64) and c.k2_tile[1] != 16:
        errors.append("dual group requires K2N16")
    # K2 tail reclaim (a drain K2 grid on the K1 partition after K1, sharing the K2 queue)
    # runs with the 8-warp K2 as well as the N16 dual group: references pass on every rank
    # for EP4/EP8/EP16 x DSv4.1/GLM5.3 (2026-11-26).
    if c.total_sms != shape.num_sms:
        errors.append("SM coverage mismatch")
    counts = (
        (c.k1_sms, c.k2_sms)
        if c.comm_backend == "p2p_direct"
        else (c.k1_sms, c.tx_sms, c.rx_sms, c.k2_sms)
    )
    if any(x < shape.sm_min_partition for x in counts):
        errors.append("SM partition below minimum")
    if any(x % shape.sm_partition_alignment for x in counts[:-1]):
        errors.append("SM alignment violation")
    if c.dispatch_warps not in (1, 2, 4):
        errors.append("dispatch warp count")
    if c.ready_queue_bundle not in (1, 2, 4, 8, 16):
        errors.append("unsupported Q catalog")
    if c.comm_backend == "p2p_direct":
        if c.tx_sms or c.rx_sms or c.token_back_mode != "epi_warps":
            errors.append("P2P protocol mismatch")
    elif c.comm_backend in ("gin_hybrid", "gin"):
        if c.dispatch_warps != 4 or c.token_back_mode != "reuse_dispatch_warps":
            errors.append("transport dispatcher reuse/progress")
        if (
            shape.ep_cross_numa_peer_count
            and shape.tokens_per_rank <= 128
            and c.combine_slots < 4
        ):
            errors.append("small cross-NUMA combine progress requires full window")
    else:
        errors.append("unsupported backend")
    if c.rank_local_combine:
        if (
            c.comm_backend != "p2p_direct"
            or c.token_back_mode != "epi_warps"
            or shape.tensor_parallel_size != 1
            or shape.expert_parallel_size > 32
            # K2 tail reclaim is compatible: the drain is the same K2 class
            # sharing the K2 queue, the rank-local tile/contributor counters
            # are device-scope atomics on the local workspace and the one-CTA
            # K2 finalizer replaces K2's own three-barrier tail.
            or (c.k2_warps == 12 and c.k2_tile[1] == 16)
        ):
            errors.append("RLC layout/protocol incompatibility")
    if c.dispatch_rank_cache and c.comm_backend != "p2p_direct":
        errors.append("rank cache requires P2P token-strided dispatch")
    if any(
        getattr(c, n) <= 0
        for n in (
            "dispatch_chunk_tokens",
            "combine_chunk_rows",
            "dispatch_channels",
            "combine_channels",
            "dispatch_slots",
            "combine_slots",
            "dispatch_local_handoff_windows",
            "dispatch_remote_handoff_windows",
            "ibgda_rc_per_pe",
            "tp_k3_chunks",
        )
    ):
        errors.append("transport capacities must be positive")
    if shape.tensor_parallel_size == 1 and c.tp_k3_chunks != 1:
        errors.append("TP1 K3 chunks must equal1")
    return tuple(errors)


def semantic_errors(c, numerical_contract):
    """Caller permission for BF16 association; never a speed threshold."""
    if numerical_contract not in NUMERICAL_CONTRACTS:
        return ("unknown numerical contract",)
    if (c.k1_tile[0] == 128 or c.k2_tile[0] == 128) and numerical_contract != "owner_bf16":
        return ("experimental M128 requires owner_bf16",)
    if c.rank_local_combine and numerical_contract != "owner_bf16":
        return ("RLC requires explicit owner_bf16 numerical permission",)
    return ()


def qualification_limits(shape):
    """Performance evidence scope, deliberately separate from hardware legality."""
    limits = []
    if shape.num_sms != 110:
        limits.append("uncalibrated SM count")
    # These independent ranges cover the preregistered training/holdout matrix.
    # They are evidence bounds, not layout illegality or model identifiers.
    if not 1 <= shape.tokens_per_rank <= 24576:
        limits.append("uncalibrated token range")
    if not 2048 <= shape.hidden <= 7168:
        limits.append("uncalibrated hidden range")
    if not 4096 <= shape.intermediate <= 8192:
        limits.append("uncalibrated intermediate range")
    if not 4 <= shape.num_topk <= 8:
        limits.append("uncalibrated top-k range")
    if not 128 <= shape.num_total_experts <= 512:
        limits.append("uncalibrated expert-count range")
    if (
        shape.expert_parallel_size != 4
        or shape.ep_same_numa_peer_count != 3
        or shape.ep_cross_numa_peer_count
    ):
        limits.append("uncalibrated EP topology")
    if shape.tensor_parallel_size != 1 or shape.data_parallel_size != 1:
        limits.append("uncalibrated parallel decomposition")
    return tuple(limits)


def _apply_overrides(c, o):
    if o is None:
        return c
    updates = {k: v for k, v in vars(o).items() if v is not None}
    if updates.get("k1_ctas_per_sm") == 2:
        updates.setdefault("dispatch_warps", 1)
    sms = [k for k in ("k1_sms", "k2_sms", "tx_sms", "rx_sms") if k in updates]
    if sms and len(sms) != 4:
        raise ValueError("SM overrides must specify K1/K2/TX/RX together")
    if "k2_tile" in updates or "k2_warps" in updates:
        # A constraint on N does not also choose a warp mode or disable tail.
        # Keep each complete proposal's unspecified fields, then filter illegal
        # combinations in enumerate_candidates. Resource flags are derived from
        # the resulting geometry even for a warp-only override.
        n = updates.get("k2_tile", c.k2_tile)[1]
        dual = updates.get("k2_warps", c.k2_warps) == 12
        updates.update(
            k2_natural_regs=n == 32 or dual,
            k2_min_blocks_per_sm=2 if n == 32 or dual else 1,
        )
    # A redundant backend override must not reset the already-selected SM partition.
    if updates.get("comm_backend", c.comm_backend) != c.comm_backend:
        raise ValueError("backend override requires transport-specific fallback")
    return replace(c, **updates)


def _base(
    shape, n1, n2, warps, stage, sms, q, dispatch, overlap, cache, rlc, tail, k1_stage
):
    return MegaMoEKernelConfig(
        comm_backend="p2p_direct",
        kernel_comm_backend="p2p_direct",
        token_back_mode="epi_warps",
        k1_tile=(64, n1, 128),
        k2_tile=(64, n2, 128),
        k2_stages=stage,
        k2_warps=warps,
        k1_sms=sms,
        k2_sms=shape.num_sms - sms,
        tx_sms=0,
        rx_sms=0,
        sm_min_partition=shape.sm_min_partition,
        sm_partition_alignment=shape.sm_partition_alignment,
        dispatch_chunk_tokens=64,
        combine_chunk_rows=16,
        dispatch_channels=2,
        combine_channels=2,
        dispatch_slots=2,
        combine_slots=2,
        combine_blocking_put=False,
        dispatch_local_handoff_windows=1,
        dispatch_remote_handoff_windows=1,
        ibgda_rc_per_pe=1,
        ibgda_rc_mapping="warp",
        tp_k3_chunks=1,
        dispatch_warps=dispatch,
        dispatch_compute_overlap=overlap,
        dispatch_rank_cache=cache,
        rank_local_combine=rlc,
        k1_ready_queue=True,
        k1_ready_queue_m_rotation=0,
        k2_ready_queue=True,
        ready_queue_bundle=q,
        k2_natural_regs=n2 == 32 or warps == 12,
        k2_min_blocks_per_sm=2 if n2 == 32 or warps == 12 else 1,
        k2_tail_reclaim=tail,
        expected_rows_per_expert=shape.expected_rows_per_expert,
        k1_stages=k1_stage,
    )


def estimate_cost(shape, c, f):
    from .fitted_cost import COEFFICIENTS, evaluate

    return Cost(*evaluate(shape, c, f, COEFFICIENTS))


def _in_cost_domain(shape, overrides):
    # Uncalibrated explicit stage overrides remain legal but use compatibility
    # selection for the other fields. Catalog limits are not kernel limits.
    if overrides and (
        overrides.k1_stages not in (None, 2, 3)
        or overrides.k2_stages not in (None, 2, 3)
    ):
        return False
    return not qualification_limits(shape) and (
        overrides is None or overrides.comm_backend in (None, "p2p_direct")
    )


def _full_profiles(shape, numerical_contract):
    for n1, n2, warps in (
        (16, 16, 12),
        (32, 16, 12),
        (32, 16, 8),
        (32, 32, 8),
        (64, 64, 8),
        (128, 128, 8),
    ):
        for k1_stage in (2, 3):
            for stage in ((2,) if warps == 12 else (2, 3)):
                for sms in (72, 80, 88):
                    for q in ((2, 4) if n2 <= 32 else (4, 8, 16)):
                        for dispatch, overlap, cache in (
                            (1, False, False),
                            (1, False, True),
                            (1, True, True),
                            (4, False, False),
                            (4, True, False),
                            (4, True, True),
                        ):
                            # RLC above top-k EP ranks is legal but opt-in
                            # (not part of the qualified candidate space).
                            for rlc in (
                                (False, True)
                                if numerical_contract == "owner_bf16"
                                and warps != 12
                                and shape.expert_parallel_size <= shape.num_topk
                                else (False,)
                            ):
                                for tail in (
                                    (False, True) if warps == 12 else (False,)
                                ):
                                    yield n1, n2, warps, k1_stage, stage, sms, q, dispatch, overlap, cache, rlc, tail


def correctness_qualification_errors(shape, c):
    # Shared-buffer repair qualified on same-NUMA EP4. Preserve the historical
    # exclusion on the unqualified cross-NUMA combination until separately tested.
    if (
        shape.expert_parallel_size == 4
        and shape.tensor_parallel_size == 1
        and shape.data_parallel_size == 1
        and shape.num_sms == 110
        and shape.ep_cross_numa_peer_count
        and c.comm_backend == "p2p_direct"
        and c.dispatch_warps == 4
        and not c.dispatch_rank_cache
    ):
        return (
            "correctness qualification: cross-NUMA dispatch4/cache-off remains unqualified",
        )
    return ()


def enumerate_candidates(
    shape,
    overrides=None,
    *,
    numerical_contract=DEFAULT_NUMERICAL_CONTRACT,
    host_expert_counts=None,
    full_catalog=False,
):
    shape.validate()
    _validate_counts(shape, host_expert_counts)
    if numerical_contract not in NUMERICAL_CONTRACTS:
        raise ValueError("unknown numerical contract")
    if not _in_cost_domain(shape, overrides):
        return ()
    result = []
    seen = set()
    # Keep the complete original proposal set for ABI27. The old81-profile
    # subset was pruned by ABI26 predictions and is not used here.
    profiles = (
        _full_profiles(shape, numerical_contract) if full_catalog else ALL_PROFILES
    )
    for (
        n1,
        n2,
        warps,
        k1_stage,
        stage,
        sms,
        q,
        dispatch,
        overlap,
        cache,
        rlc,
        tail,
    ) in profiles:
        if rlc and numerical_contract != "owner_bf16":
            continue
        c = _base(
            shape,
            n1,
            n2,
            warps,
            stage,
            sms,
            q,
            dispatch,
            overlap,
            cache,
            rlc,
            tail,
            k1_stage,
        )
        c = _apply_overrides(c, overrides)
        if c in seen:
            continue
        seen.add(c)
        if (
            legality_errors(shape, c)
            or semantic_errors(c, numerical_contract)
            or correctness_qualification_errors(shape, c)
        ):
            continue
        f = derive_features(shape, c, host_expert_counts)
        if (
            f.k1_smem_estimate > 99 * 1024
            or f.k2_smem_estimate > 99 * 1024 / c.k2_min_blocks_per_sm
        ):
            continue
        result.append(Candidate(c, f, estimate_cost(shape, c, f)))
    if not result:
        raise ValueError(
            "no candidate satisfies overrides, numerical/legality constraints and correctness qualification"
        )
    return tuple(sorted(result, key=lambda x: x.cost.total_us))


def _policy_context():
    """Explicit policy dependencies; no module lookup or import side effects."""
    from .policy_context import PolicyContext

    return PolicyContext(
        derive_features=derive_features,
        legality_errors=legality_errors,
        semantic_errors=semantic_errors,
        correctness_qualification_errors=correctness_qualification_errors,
    )


@lru_cache(maxsize=256)
def _select_cached(shape, overrides, numerical_contract, host_expert_counts):
    choices = enumerate_candidates(
        shape,
        overrides,
        numerical_contract=numerical_contract,
        host_expert_counts=host_expert_counts,
    )
    if choices:
        from .robust_policy import select

        return select(
            _policy_context(),
            shape,
            choices[0].config,
            overrides,
            numerical_contract,
            host_expert_counts,
        )[0]
    return select_compatibility_config(
        shape, overrides, numerical_contract=numerical_contract
    )


def select_compatibility_config(
    shape, overrides=None, *, numerical_contract=DEFAULT_NUMERICAL_CONTRACT
):
    # Frozen compatibility path; never represent this as a generalized cost result.
    shape.validate()
    if numerical_contract not in NUMERICAL_CONTRACTS:
        raise ValueError("unknown numerical contract")
    if numerical_contract == "ordinary_topk":
        if overrides and overrides.rank_local_combine:
            raise ValueError("RLC requires explicit owner_bf16 numerical permission")
    legacy_o = (
        _LegacyOverrides(
            **{k: v for k, v in vars(overrides).items()
               if k not in ("k1_stages", "k1_compact_tokens", "k2_compact_tokens") + _KNOB_FIELDS}
        )
        if overrides
        else None
    )
    base = _legacy(shape, legacy_o)
    if numerical_contract == "ordinary_topk" and base.rank_local_combine:
        base = _legacy(
            shape, replace(legacy_o or _LegacyOverrides(), rank_local_combine=False)
        )
    c = MegaMoEKernelConfig(
        **vars(base), k1_stages=overrides.k1_stages if overrides else None,
        k1_compact_tokens=bool(overrides.k1_compact_tokens) if overrides else False,
        k2_compact_tokens=bool(overrides.k2_compact_tokens) if overrides else False
    )
    c = _apply_knobs(c, overrides)
    errors = (
        legality_errors(shape, c)
        + semantic_errors(c, numerical_contract)
        + correctness_qualification_errors(shape, c)
    )
    if errors:
        raise ValueError("; ".join(errors))
    return c


def policy_asdict(c):
    """``asdict`` for matching qualified profile records: residency knobs at
    their default are omitted so records written before they existed still
    match; a non-default knob is kept (the profile then no longer applies)."""
    d = asdict(c)
    for k in _KNOB_FIELDS:
        if d.get(k) == _KNOB_DEFAULTS[k]:
            d.pop(k)
    for k in _OVERLAY_DEFAULTS:
        # Resolved after every policy layer; never part of a policy record.
        d.pop(k, None)
    return d


@dataclass(frozen=True)
class TransportOverlay:
    """Explicit transport-overlay knobs (None: tuned-table knob, else default).

    Kept out of ``MegaMoEHeuristicOverrides`` so the selection layers (and
    their qualified policy records) see the same inputs with or without them."""

    k1_t0_prefetch: Optional[int] = None
    push_dispatch: Optional[bool] = None
    xnuma_pack: Optional[bool] = None
    xnuma_chunks: Optional[int] = None


def _default_push_dispatch(shape, config) -> bool:
    return bool(
        config.kernel_comm_backend == "p2p_direct"
        and 1 < shape.expert_parallel_size <= PUSH_DISPATCH_MAX_EP
        and shape.ep_same_numa_peer_count > 0
        and shape.tokens_per_rank <= PUSH_DISPATCH_MAX_TOKENS
    )


def _default_k1_t0_prefetch(shape, config, push: bool) -> int:
    # The static queue order only pays with push dispatch: with PCIe peer-read
    # pulls the expert-major order makes K1 CTAs wait on slow tiles (DSv4.1
    # EP8 T32/T64 +3.4/+2.1 % without push).
    return (K1_T0_PREFETCH_DEFAULT_K_TILES if (
        push
        and config.kernel_comm_backend == "p2p_direct"
        and config.k1_ready_queue
        and 1 < shape.expert_parallel_size <= K1_T0_PREFETCH_MAX_EP
        and shape.ep_cross_numa_peer_count == 0
    ) else 0)


def select_transport_overlay(shape, config, overlay=None):
    """Resolve the transport overlay knobs on a selected configuration.

    Runs after every other selection layer (API and runner). Per knob: an
    explicit value wins, then the tuned-table anchor's knob, then the default
    rule; a knob the configuration cannot use falls back to off."""
    from . import tuned_table

    overlay = overlay or TransportOverlay()
    entry = tuned_table.lookup(shape)
    knobs = entry["knobs"] if entry is not None else {}
    push = overlay.push_dispatch
    if push is None and knobs.get("push_dispatch") is not None:
        push = knobs["push_dispatch"] == "on"
    if push is None:
        push = _default_push_dispatch(shape, config)
    if push and (config.kernel_comm_backend != "p2p_direct" or shape.expert_parallel_size <= 1):
        if overlay.push_dispatch:
            raise ValueError("push_dispatch needs the p2p_direct kernel transport and EP peers")
        push = False
    t0 = overlay.k1_t0_prefetch
    if t0 is None and knobs.get("k1_t0_prefetch") is not None:
        t0 = int(knobs["k1_t0_prefetch"])
    if t0 is None:
        t0 = _default_k1_t0_prefetch(shape, config, push)
    if t0 and (config.kernel_comm_backend != "p2p_direct" or not config.k1_ready_queue):
        if overlay.k1_t0_prefetch:
            raise ValueError("k1_t0_prefetch needs the p2p_direct kernel transport and the K1 ready queue")
        t0 = 0
    pack = overlay.xnuma_pack
    if pack is None and knobs.get("xnuma_pack") is not None:
        pack = knobs["xnuma_pack"] == "on"
    if pack is None:
        pack = (config.kernel_comm_backend == "p2p_direct"
                and select_xnuma_pack(shape.tokens_per_rank, shape.expert_parallel_size))
    if config.kernel_comm_backend != "p2p_direct":
        pack = False
    chunks = overlay.xnuma_chunks
    if chunks is None and knobs.get("xnuma_chunks") is not None:
        chunks = int(knobs["xnuma_chunks"])
    if chunks is None:
        chunks = select_xnuma_chunks(
            shape.tokens_per_rank, shape.expert_parallel_size, xnuma_cross_peers(shape),
            shape.num_total_experts // shape.expert_parallel_size,
            signature=(shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts),
            num_sms=shape.num_sms)
    if config.kernel_comm_backend != "p2p_direct" or chunks < 0:
        chunks = 0
    if chunks:
        pack = False  # the chunked dispatch replaces pack
    if (t0, push, pack, chunks) != (config.k1_t0_prefetch, config.push_dispatch, config.xnuma_pack,
                                    config.xnuma_chunks):
        config = replace(config, k1_t0_prefetch=t0, push_dispatch=push, xnuma_pack=pack,
                         xnuma_chunks=chunks)
    check_launch_safety(shape, config)
    return config


def check_launch_safety(shape, config) -> None:
    """Reject resolved configurations known to hang at the first launch.

    ``select_transport_overlay`` is the last layer of every selection (API and
    runner: heuristic defaults, table entries and caller overrides), so this
    is the single gate.

    ``k2_launch_factor=2`` with ``k2_tail_reclaim`` off never finishes its
    first launch with an 8-warp K2 N16 tile (DSv4.1, T16, K1 N32 dual: EP4
    p2p_direct and EP8 p2p_split, 300 s timeouts, 2026-11-25; the W4A8 port
    hangs the same way). Unlike W4A8, the same knobs with a K2 N32 tile run
    and pass the reference check on NVFP4 p2p_split EP8, so only the N16 tile
    is rejected. Likely the second K2 CTA per SM is not co-resident while the
    non-reclaim K2 tail waits for the whole grid; not analysed further.
    """
    if config.k2_launch_factor == 2 and not config.k2_tail_reclaim and config.k2_tile[1] == 16:
        raise ValueError(
            "k2_launch_factor=2 with k2_tail_reclaim off hangs at the first launch with a "
            "K2 N16 tile; set k2_tail_reclaim=on, k2_launch_factor=1 or a K2 N32 tile")


def _apply_knobs(c, overrides):
    """Residency knobs from overrides, applied after every selection layer."""
    if overrides is None:
        return c
    knobs = {k: getattr(overrides, k) for k in _KNOB_FIELDS if getattr(overrides, k, None) is not None}
    if not knobs or all(getattr(c, k) == v for k, v in knobs.items()):
        return c
    if knobs.get("k1_ctas_per_sm") == 2 and getattr(overrides, "dispatch_warps", None) is None:
        knobs["dispatch_warps"] = 1
    return replace(c, **knobs)


# Generic decode preset for shapes without a table (another model, SM count or
# device), applied like a table entry at the call's token count: knobs
# relative to the rule-based selection, explicit overrides win. Scope: EP8
# p2p_split (ep8_2numa, folded) up to GENERIC_DECODE_MAX_TOKENS tokens per
# rank and RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT expected rows per expert,
# never where a table exists for the (signature, topology) on the table
# device. EP4 in one NUMA node keeps the calibrated candidate selector, whose
# domain is a shape range rather than a model list. See RESULTS.md for the
# held-out GLM-5.3 / DSv4-Flash measurements behind the knobs.
GENERIC_DECODE_MAX_TOKENS = 128
GENERIC_DECODE_TOPOLOGIES = ("ep8_2numa",)
GENERIC_DECODE_KNOBS = dict(k2_n=64, weight_prefetch_ahead=4, xnuma_fsplit=4, fc1_utility_postprocess="on")
# Three K1 stages help above this many tokens per rank and hurt below.
GENERIC_DECODE_K1_STAGES3_MIN_TOKENS = 64


def generic_decode_knobs(shape) -> Optional[dict]:
    """Table-format knobs of the generic decode preset for ``shape``, or None."""
    from . import tuned_table

    if not (1 <= shape.tokens_per_rank <= GENERIC_DECODE_MAX_TOKENS
            and shape.expected_rows_per_expert <= RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT
            and shape.ep_cross_numa_peer_count == 0):
        return None
    topology = tuned_table.layout_of(shape)
    if topology not in GENERIC_DECODE_TOPOLOGIES:
        return None
    signature = (shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts)
    if tuned_table.has_table(signature, topology, tuned_table.device_of(shape)):
        return None
    knobs = dict(GENERIC_DECODE_KNOBS)
    if shape.tokens_per_rank > GENERIC_DECODE_K1_STAGES3_MIN_TOKENS:
        knobs["k1_stages"] = 3
    if topology == "ep8_2numa":
        knobs["backend"] = "p2p_split"
    return knobs


# p2p_split early forwarder (``select_xnuma_early_forwarder``): smallest call.
XNUMA_EARLY_FORWARDER_MIN_TOKENS = 512


def select_xnuma_early_forwarder(config, tokens_per_rank: int) -> bool:
    """p2p_split: fork the cross-NUMA forwarder at graph start on K2's Green
    Context (co-resident with the K2 workers) instead of after K1 retired.

    The forwarder returns each owner's finished experts to the cross-NUMA
    sources over GIN (~44 GB/s per GPU on the 2 x 4 RTX PRO 5000 host).
    Forked after K1, all of it (one BF16 hidden row per cross route) is
    issued after K1 and lands after K2. Early, it overlaps K1.
    Only with K2 tail reclaim: the regular K2 workers otherwise end with their
    own grid tail and a co-resident forwarder serializes K2 (W4A8: 2 x slower
    cross dispatch, returns after K2 exit). Only for prefill calls (an N128
    tile, at least XNUMA_EARLY_FORWARDER_MIN_TOKENS tokens per rank): at decode
    sizes the polling CTAs on K2's SMs cost more than they save (W4A8 T64
    +2.3 %).
    """
    return bool(
        config.comm_backend == "p2p_direct"
        and config.kernel_comm_backend == "p2p_direct"
        and config.k2_tail_reclaim
        and 128 in (config.k1_tile[1], config.k2_tile[1])
        and tokens_per_rank >= XNUMA_EARLY_FORWARDER_MIN_TOKENS
    )


def select_megamoe_config(
    shape,
    overrides=None,
    *,
    numerical_contract=DEFAULT_NUMERICAL_CONTRACT,
    host_expert_counts=None,
    tuning_config=None,
    hardware=None,
    generic_decode_preset=True,
):
    """Return a complete config. Callers must explicitly permit owner BF16 order.

    ``generic_decode_preset=False`` keeps the rule-based selection where the
    generic decode preset would apply (the tuner measures table knobs against
    it)."""
    _validate_counts(shape, host_expert_counts)
    if tuning_config is None and host_expert_counts is None:
        overrides = _with_tuned_table(shape, overrides, numerical_contract,
                                      generic_decode_preset=generic_decode_preset)
    return _select_with_profiles(shape, overrides, numerical_contract, host_expert_counts,
                                 tuning_config, hardware)[0]


# Geometry resolved at the anchor and pinned for every token count mapped to it.
_PINNED_FROM_ANCHOR = (
    "k1_tile", "k2_tile", "k1_stages", "k2_stages", "k2_warps", "ready_queue_bundle",
    "k1_sms", "k2_sms", "tx_sms", "rx_sms", "k2_tail_reclaim", "dispatch_warps",
    "dispatch_rank_cache", "dispatch_compute_overlap", "dispatch_chunk_tokens",
    "k1_ctas_per_sm", "k2_launch_factor", "weight_prefetch_ahead", "xnuma_fsplit",
)


def _with_tuned_table(shape, overrides, contract, *, generic_decode_preset=True):
    """Fill unset overrides from the ``tuned_table.json`` anchor entry.

    Knobs are the runner flags the tuner measured on top of the built-in
    selection. The configuration measured at the anchor is resolved and its
    geometry pinned, so every token count mapped to the anchor runs it;
    explicit overrides win. A caller-forced backend other than the entry's
    leaves the table out.
    """
    from . import tuned_table

    entry = tuned_table.lookup(shape, contract)
    if entry is None and generic_decode_preset:
        knobs = generic_decode_knobs(shape)
        if knobs is not None:
            # Applied exactly like a table anchor at this token count.
            entry = dict(tokens=shape.tokens_per_rank, knobs=knobs)
    if entry is None:
        return overrides
    table = tuned_table.overrides_for(entry["knobs"])
    user = {k: v for k, v in vars(overrides).items() if v is not None} if overrides else {}
    if "comm_backend" in user and user["comm_backend"] != table.get("comm_backend", user["comm_backend"]):
        return overrides
    if table.get("rank_local_combine") and (
            contract != "owner_bf16"
            or user.get("k2_warps") == 12
            or user.get("comm_backend", "p2p_direct") != "p2p_direct"
            or user.get("token_back_mode", "epi_warps") != "epi_warps"):
        # The anchor's rank-local combine needs the owner_bf16 permission and
        # the 8-warp K2 / epi-warp token-back; a caller forcing otherwise
        # keeps the anchor's other knobs without it.
        table.pop("rank_local_combine")
    if not (set(table) - {"comm_backend"}):
        return overrides  # the default won at this anchor
    anchor = replace(shape, tokens_per_rank=int(entry["tokens"]))
    tuned_table.with_ep_layout(anchor, num_hosts=getattr(shape, "ep_num_hosts", 0),
                               p2p_domain_size=getattr(shape, "ep_p2p_domain_size", 0))
    try:
        measured = _select_with_profiles(
            anchor, MegaMoEHeuristicOverrides(**table), contract, None, None, None)[0]
    except ValueError:
        return overrides  # not representable for this contract
    merged = {name: getattr(measured, name) for name in _PINNED_FROM_ANCHOR}
    merged.update(table)
    if shape.expected_rows_per_expert > RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT:
        merged.update(k1_ctas_per_sm=1, k2_launch_factor=1)
        if measured.k1_ctas_per_sm == 2:
            merged.pop("dispatch_warps", None)
    merged.update(user)
    return MegaMoEHeuristicOverrides(**merged)


@lru_cache(maxsize=256)
def _select_with_profiles(shape, overrides, contract, counts, tuning_config, hardware):
    # Cache the FINAL immutable config, including policy and offline validation.
    # Diagnostics are private cache state; explain_selection returns a deep copy.
    # The existing selector remains the anchor and authoritative override validator.
    base = _select_cached(shape, overrides, contract, counts)
    from .model_policy import select as select_model
    selected, builtin = select_model(shape, base, overrides, contract, counts)
    info = dict(builtin=builtin, offline=None, source=(
        'builtin_model' if builtin['matched'] else 'general'))
    if tuning_config is not None:
        from .tuning_config import resolve_tuning
        tuned, detail = resolve_tuning(tuning_config, shape, overrides, contract, hardware)
        info['offline'] = detail
        if tuned is not None:
            return _apply_knobs(tuned, overrides), deepcopy(dict(info, source='offline_tuning'))
    from .compact_policy import select as select_compact
    selected, info["compact"] = select_compact(shape, selected, overrides, contract, counts)
    return _apply_knobs(selected, overrides), deepcopy(info)


def explain_selection(
    shape,
    overrides=None,
    *,
    numerical_contract=DEFAULT_NUMERICAL_CONTRACT,
    host_expert_counts=None,
    tuning_config=None,
    hardware=None,
):
    _validate_counts(shape, host_expert_counts)
    selected, profile_info = _select_with_profiles(
        shape, overrides, numerical_contract, host_expert_counts, tuning_config, hardware
    )
    choices = enumerate_candidates(
        shape,
        overrides,
        numerical_contract=numerical_contract,
        host_expert_counts=host_expert_counts,
    )
    from .fitted_cost import describe_rlc_path, describe_service
    from .robust_policy import select as select_robust

    return dict(
        model_version=MODEL_VERSION,
        profiles=deepcopy(profile_info),
        catalog_version=CATALOG_VERSION,
        numerical_contract=numerical_contract,
        rlc_path_features=describe_rlc_path(
            shape, selected, derive_features(shape, selected, host_expert_counts)
        ),
        service_features=(
            describe_service(
                shape, selected, derive_features(shape, selected, host_expert_counts)
            )
            if choices
            else dict(
                applicable=False,
                reason="compatibility fallback outside calibrated cost domain",
            )
        ),
        route_statistics=(
            "caller_host_counts"
            if host_expert_counts is not None
            else "uniform_poisson_estimate"
        ),
        communication_statistics="estimated_owner_probability_and_traffic",
        mode="route_robust_policy" if choices else "legacy_compatibility_fallback",
        candidate_count=len(choices),
        robust_policy=(
            select_robust(
                _policy_context(),
                shape,
                choices[0].config,
                overrides,
                numerical_contract,
                host_expert_counts,
            )[1]
            if choices
            else None
        ),
        qualification_limits=qualification_limits(shape),
        selected=asdict(selected),
        alternatives=[asdict(x) for x in choices[:8]],
        fixed_build=dict(
            k1_stages=selected.k1_stages or "legacy kernel default",
            scheduler_stages=2,
            fc2_ready_bundle_k_tiles=12,
            k2_token_stripe=2,
            flag_batch=4,
            epi_flag_batch=(1, 1),
            cluster=(1, 1, 1),
        ),
        qualification="experimental; performance/compiled resources require offline validation",
    )


# Prefill main-loop options (``Sm120JitConfig.mainloop_opt``) chosen when a
# K1 or K2 token tile is N128 on a p2p_direct world of at most four EP ranks:
# bit 1 (skip empty 32-token chunks of partial N128 tiles) | bit 32 (K2 output
# rows staged in SMEM). Decode tiles never read the bits.
PREFILL_MAINLOOP_OPT = 33
# Decode: bit 64 only, the expert-grouped K1 publish (groups of 4 token tiles
# of a multi-tile expert, M-tile major / token-tile minor; single-tile experts
# keep the per-tile publish). Under power-law routing a hot expert's token
# tiles are otherwise published as their rows arrive and partly re-stream the
# expert's FC1 weights. Taken only where the EP4 gate (110 SMs, balanced +
# power_law, seeds 9341 + 6197) passed: K1 N16 tiles above
# DECODE_MAINLOOP_OPT_MIN_TOKENS tokens per rank, i.e. DSv4.1 T128 (power_law
# -2.48 / -1.36 %, balanced -0.04 / +0.07 %). DSv4.1 T16/T64 are neutral
# (-0.3 .. +0.1 %); GLM5.3 power_law loses at T128 (K1 N32: +2.05 / +1.46 %)
# and T16 (+0.5 %) with any group size (2/4/8) or order: its extra token tiles
# are mostly L2-served already, so holding them until the group's last token
# tile only delays K1 (and the K2 work behind it).
DECODE_MAINLOOP_OPT = 64
DECODE_MAINLOOP_OPT_MIN_TOKENS = 65
DECODE_MAINLOOP_OPT_MAX_TOKENS = 128
DECODE_MAINLOOP_OPT_MAX_EP = 4
DECODE_MAINLOOP_OPT_K1_TOKENS = 16


def select_mainloop_opt(shape, config) -> int:
    """Default ``Sm120JitConfig.mainloop_opt`` for a resolved configuration.

    ``PREFILL_MAINLOOP_OPT`` when a K1 or K2 token tile is N128 on a
    p2p_direct world of at most four EP ranks; ``DECODE_MAINLOOP_OPT`` for
    decode calls (``DECODE_MAINLOOP_OPT_MIN_TOKENS`` ..
    ``DECODE_MAINLOOP_OPT_MAX_TOKENS`` tokens per rank, K1 N16 tile, K1 ready
    queue, no N128 tile) on a single-NUMA p2p_direct world of at most
    ``DECODE_MAINLOOP_OPT_MAX_EP`` ranks; otherwise 0."""
    p2p_direct = (config.comm_backend == "p2p_direct"
                  and config.kernel_comm_backend == "p2p_direct")
    n128 = config.k1_tile[1] == 128 or config.k2_tile[1] == 128
    if n128 and shape.expert_parallel_size <= 4 and p2p_direct:
        return PREFILL_MAINLOOP_OPT
    if (
        p2p_direct
        and not n128
        and shape.ep_cross_numa_peer_count == 0
        and shape.expert_parallel_size <= DECODE_MAINLOOP_OPT_MAX_EP
        and DECODE_MAINLOOP_OPT_MIN_TOKENS <= shape.tokens_per_rank <= DECODE_MAINLOOP_OPT_MAX_TOKENS
        and config.k1_ready_queue
        and config.k1_tile[1] == DECODE_MAINLOOP_OPT_K1_TOKENS
    ):
        return DECODE_MAINLOOP_OPT
    return 0


__all__ = [
    "PREFILL_MAINLOOP_OPT",
    "DECODE_MAINLOOP_OPT",
    "select_mainloop_opt",
    "K1_T0_PREFETCH_DEFAULT_K_TILES",
    "PUSH_DISPATCH_MAX_TOKENS",
    "XNUMA_PACK_MIN_TOKENS",
    "select_xnuma_pack",
    "XNUMA_CHUNKS_G",
    "XNUMA_CHUNKS_MEASURED",
    "XNUMA_CHUNKS_ANCHORS",
    "select_xnuma_chunks",
    "xnuma_cross_peers",
    "XNUMA_OWNER_COMBINE_ANCHORS",
    "select_xnuma_owner_combine",
    "K1_T0_PREFETCH_MAX_K_TILES",
    "TransportOverlay",
    "check_launch_safety",
    "GENERIC_DECODE_KNOBS",
    "generic_decode_knobs",
    "select_transport_overlay",
    "MegaMoEHeuristicInput",
    "MegaMoEHeuristicOverrides",
    "MegaMoEKernelConfig",
    "select_megamoe_config",
    "enumerate_candidates",
    "derive_features",
    "legality_errors",
    "semantic_errors",
    "qualification_limits",
    "explain_selection",
    "select_compatibility_config",
    "select_xnuma_early_forwarder",
]
