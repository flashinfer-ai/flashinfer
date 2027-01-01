"""Deterministic launch heuristics for the SM120 MegaMoE kernel.

This module is deliberately independent of torch, CUDA, NVSHMEM, argparse,
and process environment state.  The FlashInfer-facing call path can therefore
select one JIT configuration with a small amount of integer arithmetic; the
benchmark runner may apply explicit user overrides after selection.
One exception: the default backend of an unfolded cross-NUMA EP world
(``tuned_table.preferred_ep8_backend``) reads a cached driver capability (the
CUDA 13.1 structured SM split the GIN-ring hybrid needs; see
``runtime.driver_caps``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional, Tuple


Tile = Tuple[int, int, int]

# Legacy same-NUMA EP4 decode buckets validated on RTX Pro 5000. This
# layer keeps K1 N32. The independently qualified FC1 overlay below adds
# utility postprocessing; N16 remains explicit after routing holdouts. The mapping value is
# the ready-queue bundle selected by the controlled N16 sweep. Keep the
# single-group K2 until the dual-group 76-CTA replay lifecycle is proven safe
# for the full 4096-wide production shape.
_DECODE_SPLIT_K2_N16_BUNDLE_BY_BUCKET = {
    7: 1,
    16: 2,
    32: 1,
    64: 2,
}
_DECODE_ROW_BUCKETS = (7, 16, 32, 64, 128, 168, 256, 320)

# The N16 selector is production-ready for the validated decode buckets.
# Dual-N8 is enabled only in the bounded full-width EP4 window where it is
# neutral on uniform routing and wins as routing skew grows. Benchmarks may
# select the single- or dual-group path with an explicit k2_warps override.
_ENABLE_PRODUCTION_DECODE_N16 = True
_DUAL_N8_DEFAULT_BUCKETS = (7, 16, 32, 64)


def _rank_local_combine_tuning_min_tokens(
    hidden: int, intermediate: int, num_topk: int, num_total_experts: int
) -> Optional[int]:
    # Bounded same-NUMA EP4 presets measured with the cache acquire fix.
    return {
        (4096, 4096, 6, 256): 4096,
        (7168, 6144, 6, 384): 8192,
    }.get((hidden, intermediate, num_topk, num_total_experts))


def _select_decode_row_bucket(rows_per_rank: int) -> Optional[int]:
    if rows_per_rank <= 0:
        raise ValueError("rows_per_rank must be positive")
    for bucket in _DECODE_ROW_BUCKETS:
        if rows_per_rank <= bucket:
            return bucket
    return None


# Blocking IBGDA puts avoid a long late-combine quiet/drain for large payloads,
# but make tiny transfers pay the blocking round trip for every chunk.  This
# byte threshold came from the RTX Pro 5000 EP8 scan and is intentionally
# expressed in transport work rather than model names or token-only bands.
_COMBINE_BLOCKING_PUT_BYTES_PER_PEER = 3 * 1024 * 1024
_COMBINE_BLOCKING_PUT_MAX_CHUNK_BYTES = 128 * 1024
_DISPATCH_MAX_IBGDA_CHUNK_BYTES = 384 * 1024

# Same-NUMA EP4 dispatch caches one MXFP8 activation row per
# (source rank, token) and reuses it when several top-k routes land on the
# same expert owner. T16 saves too few completed remote pulls because most
# duplicates arrive while the owner route is still in flight; the 1 MiB
# traffic floor and duplicate-opportunity floor start at the measured T128 win
# for DSV4-flash without naming that model in the selector. The row floor
# prevents a very wide hidden dimension from enabling the cache before enough
# owner publications can complete to avoid in-flight fallback.
_DISPATCH_RANK_CACHE_MIN_DUPLICATE_ROWS = 240.0
_DISPATCH_RANK_CACHE_MIN_SAVED_BYTES = 1024 * 1024
_DISPATCH_RANK_CACHE_MIN_SAVED_FRACTION = 0.20

# The measured RTX Pro 5000 presets remain the tuning anchors, but their SM
# counts must scale to the physical device.  Green Context requires every
# explicitly requested group except the final remainder to respect the
# device's co-schedule alignment.
_REFERENCE_SM_COUNT = 110
_LOCAL_N64_SM_PARTITION = (80, 30)
_LOCAL_DEFAULT_SM_PARTITION = (72, 38)
_HYBRID_SM_PARTITION = (48, 16, 16, 30)


def _scale_sm_partition(
    *,
    num_sms: int,
    reference_counts: Tuple[int, ...],
    min_partition: int,
    alignment: int,
) -> Tuple[int, ...]:
    """Scale a 110-SM preset while preserving Green Context constraints."""

    if sum(reference_counts) != _REFERENCE_SM_COUNT:
        raise ValueError(
            f"reference partition must cover {_REFERENCE_SM_COUNT} SMs, "
            f"got {reference_counts}"
        )
    if num_sms < min_partition * len(reference_counts):
        raise ValueError(
            f"{num_sms} SMs cannot form {len(reference_counts)} partitions "
            f"of at least {min_partition} SMs"
        )

    aligned_minimum = (
        (min_partition + alignment - 1) // alignment * alignment
    )
    targets = tuple(
        num_sms * count / _REFERENCE_SM_COUNT
        for count in reference_counts
    )
    counts = []
    for target in targets[:-1]:
        units = int(target / alignment + 0.5)
        counts.append(max(aligned_minimum, units * alignment))

    remainder = num_sms - sum(counts)
    while remainder < min_partition:
        candidates = [
            index
            for index, count in enumerate(counts)
            if count - alignment >= aligned_minimum
        ]
        if not candidates:
            raise ValueError(
                f"cannot align partition {reference_counts} to {num_sms} SMs"
            )
        # Choose the adjustment with the smallest increase in ratio error.
        index = min(
            candidates,
            key=lambda candidate: (
                abs(counts[candidate] - alignment - targets[candidate])
                - abs(counts[candidate] - targets[candidate])
            ),
        )
        counts[index] -= alignment
        remainder += alignment

    return (*counts, remainder)

# Largest expected rows per expert at which two resident CTAs of one kernel
# per SM (k1_ctas_per_sm=2, k2_launch_factor=2) were found bit-exact.
RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT = 32.0

# Push dispatch (``MegaMoEKernelConfig.push_dispatch``): each source writes the
# rows routed to a same-NUMA peer into a local shadow on that peer, so K1 pulls
# from local memory instead of issuing PCIe P2P reads (which take tens of us
# per row on RTX Pro 5000 hosts). Costs one input span per EP rank of
# symmetric memory; on by default up to this many tokens per rank (DSv4.1
# EP4/EP8 ABBA: -1.1 to -3.7 % at 16-64 tokens, +1.1 to +2.6 % at 128, where
# pushing every routed row costs more than the slower pull).
PUSH_DISPATCH_MAX_TOKENS = 64
# Prefill main-loop options (``Sm120JitConfig.mainloop_opt``) chosen when the
# caller leaves them unset: 1|4|8|16|32 (partial-tile chunk skip, K1/K2
# dual-N64 compute groups, deeper K1 weight pipeline, K2 staged row stores).
# Every bit acts only on a kernel whose token tile is N128, so N16/N32/N64
# kernels compile the original code. Qualified on the 110-SM p2p_direct EP4
# DSv4.1-Flash / GLM-5.3 shapes (reference checks, 300-replay determinism,
# ABBA p50 at T1024..8192); not yet on EP8/EP16 or the network backends.
PREFILL_MAINLOOP_OPT = 125
PREFILL_MAINLOOP_OPT_MAX_EP = 4
# p2p_split worlds (``ep_numa_split``: same-NUMA P2P plus cross-NUMA shadows)
# up to this EP size also take the options.
PREFILL_MAINLOOP_OPT_SPLIT_MAX_EP = 16
# Decode (no N128 tile, up to DECODE_MAINLOOP_OPT_MAX_TOKENS tokens per rank):
# bit 64 only, the expert-grouped K1 publish. A hot expert's token tiles are
# otherwise published one by one as their rows arrive and each re-streams the
# expert's whole FC1 weight set from DRAM (power-law decode: the hot rank runs
# 1.3-1.4x the balanced K1 tile count at the same touched-expert bytes).
# Grouped, the CTAs claiming consecutive positions read each weight tile
# together (M-tile major / token-tile minor). Experts with one token tile
# (balanced decode) keep the per-tile publish. Qualified on 110-SM
# p2p_direct EP4 (DSv4.1 / GLM-5.3, T16-T128).
DECODE_MAINLOOP_OPT = 64
# K1 reset-barrier elision under the K2 finalizer (``token_comm.reset_barrier_elided``)
# applies to K1 grids of at most this many resident CTAs (k1_sms * k1_ctas_per_sm).
# Without the barrier every K1 CTA starts its push while the t=0 FC1 weight
# prefetch burst (one weight tile per CTA) is in flight; the reset barrier used
# to overlap that burst. EP4 ABBA (elided vs kept, p50): -0.2..-0.7 % on GLM-5.3
# T16/T64 (88/72 CTAs) and DSv4.1 T64/T128 (128 CTAs), but +0.3/+0.7 %
# (balanced/power-law) on the DSv4.1 T7-T32 preset with 160 CTAs (80 SMs x 2),
# whose ~26 MB burst delays the push and the dispatch barrier by 4-6 us.
RESET_BARRIER_ELISION_MAX_K1_CTAS = 128
# On p2p_split small decode (T <= 16), cross-NUMA dispatch runs on the xnuma
# sender stream rather than K1 CTAs, so 160-CTA K1 grids (80 SMs x 2) do not
# collide with push_inputs and benefit cleanly from reset-barrier elision.
RESET_BARRIER_ELISION_SPLIT_MAX_K1_CTAS = 160
RESET_BARRIER_ELISION_SPLIT_MAX_TOKENS = 16
# Fused single-kernel decode (B3: FC1+FC2 in one persistent kernel, co-scheduled
# with the cross-NUMA forwarder without Green Context partitioning) on p2p_split
# small decode. Measured across 110-SM RTX PRO 5000 and 156-SM RTX PRO 6000D,
# DSv4.1-Flash and GLM-5.3, EP8 and EP16, balanced and power-law: wins or ties
# 100% at T <= 16 (zero regressions); at T=32 power-law EP16 split is slightly
# faster, so the automatic cutoff is T <= 16.
FUSED_SINGLE_KERNEL_MAX_TOKENS = 16
FUSED_SINGLE_KERNEL_CO_RESERVE_SMS = 4
DECODE_MAINLOOP_OPT_MAX_TOKENS = 128
DECODE_MAINLOOP_OPT_MAX_EP = 4
# p2p_split (ep_numa_split) decode defaults (EP <= 8, no N128 tile):
#   T=64:       bit 64 (grouped K1 publish + hot_weight_normal_eviction)
#   T=128..256: bit 112 (64 | 32 | 16: adds K2 staged 16B stores + K1 A-stage deepening)
DECODE_MAINLOOP_OPT_STAGED = DECODE_MAINLOOP_OPT | 32
DECODE_MAINLOOP_OPT_STAGED_ADEEP = DECODE_MAINLOOP_OPT_STAGED | 16
DECODE_MAINLOOP_OPT_SPLIT_MAX_EP = 16
DECODE_MAINLOOP_OPT_SPLIT_MIN_TOKENS = 64
DECODE_MAINLOOP_OPT_SPLIT_MAX_TOKENS = 256
DECODE_STAGED_STORE_SPLIT_MIN_TOKENS = 128

# t=0 FC1 weight prefetch (``MegaMoEKernelConfig.k1_t0_prefetch``), in K tiles
# of the K1 MMA tile; values above the K extent prefetch the whole tile. The
# default prefetches each K1 CTA's whole expected first weight tile (and its
# scales) for decode calls with push dispatch (up to PUSH_DISPATCH_MAX_TOKENS
# tokens) on one host (EP <= 8). DSv4.1 ABBA on top of the fused reset and
# the fenced publish: EP8 T16 -1.1 %, T32 -1.6 %; EP4 T16 -0.3 %. Prefetching a
# second claim per CTA or pacing the stream measured slower (the burst
# already delays the latency-bound reset barrier/push/prep by a few us).
K1_T0_PREFETCH_MAX_K_TILES = 64
K1_T0_PREFETCH_DEFAULT_K_TILES = K1_T0_PREFETCH_MAX_K_TILES
K1_T0_PREFETCH_MAX_EP = 16

# Packed p2p_split dispatch (``XnumaLayout.pack``): each source sends a cross
# owner only the rows routed to it (staged in token order, plus a token ->
# row map) instead of its whole input span. The span puts are NIC-bandwidth
# bound (EP16: 12 network peers per rank), while only 1 - (1 - 1/ep)^topk of
# the tokens reach a given owner. Staging costs the sender (which precedes
# K1) a few us, so small calls keep the span put. Minimum tokens per rank per
# EP size; EP sizes not listed never pack.
XNUMA_PACK_MIN_TOKENS = {16: 32}


# Forwarder-side owner combine (``XnumaLayout.ocomb``): the p2p_split forwarder
# returns one BF16 partial per (token, owner) to a cross-NUMA source instead of
# one row per route (EP8 top-k 6: 4.4 instead of 6 rows per token); K3 sums
# owner partials in ascending owner order (rank-local numerical contract).
# Default only where the ABBA gate passed (110-SM RTX Pro 5000, table defaults
# otherwise; geomean over balanced/power_law < -0.5 % vs the incumbent and no
# route > +0.5 % vs the owner-combine-off default):
# (EP, (hidden, intermediate, top-k, experts)) -> gated decode anchors. A call
# uses the decision of its nearest measured anchor (16 | 64 | 128 tokens per
# rank, windows below); larger calls were not measured and keep it off.
# Re-gated on top of the chunked dispatch (XNUMA_CHUNKS; EP8 2 seeds, EP16 1-2):
# EP8 dsv41 T64 -1.29 %, glm53 T128 -4.83 %; EP16 dsv41 T128 -0.95 %, glm53 T64
# -2.79 %, T128 -4.66 %. Off: T16 everywhere (EP8 dsv41 +0.21 %, glm53 -0.41 %;
# EP16 dsv41 +0.15 % with balanced +0.76 %, glm53 -0.39 %), EP8 dsv41 T128
# -0.28 %, EP8 glm53 T64 +0.15 %, EP16 dsv41 T64 -0.36 %.
XNUMA_OWNER_COMBINE_ANCHORS = {
    # dsv41 EP8 disabled after tile_fwd + fused scatter+K3 + k2_head_pf:
    # owner_combine=off beats on at both T=32 (-14.3 us dual-route with
    # evict_first + 96 MB t0_pf + k2_head_pf) and T=64 (-1.0/-6.1 us alone,
    # -7.2/-4.1 us with k2_head_pf).
    (8, (4096, 4096, 8, 288)): (128,),
    (16, (5120, 4608, 6, 384)): (128,),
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
    """Default forwarder-side owner combine for a p2p_split call.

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


def select_xnuma_pack(tokens_per_rank: int, expert_parallel_size: int) -> bool:
    """Default packed p2p_split dispatch for a call size and EP size."""
    lo = XNUMA_PACK_MIN_TOKENS.get(int(expert_parallel_size))
    return lo is not None and int(tokens_per_rank) >= lo


# Chunked p2p_split dispatch (``XnumaLayout.chunks``, "scheme A"): the record
# (+ token -> packed-row map, scales and weights) is put first with its own
# commit, so K1's dispatch barrier no longer waits for the activation rows;
# those follow in ``chunks`` puts ordered by owner-local expert (only the rows
# routed to the owner), one commit per chunk, and K1's pull waits for the
# chunk of each cross row it reads. Per EP size: (minimum tokens per rank,
# chunk count); EP sizes not listed keep the span / packed dispatch.
XNUMA_CHUNKS = {4: (512, 11), 8: (64, 8), 16: (16, 4)}
# Largest tokens per rank that still defaults to the chunked dispatch (EP
# sizes not listed: no bound). The chunked dispatch sends each cross owner
# only its routed rows, so a source splits its NIC rate over the owners it
# routes to; the span dispatch puts the same span to every cross owner, so a
# receiving NIC never gets more than one line rate. With skewed routes (an
# owner taking more than 1/n_cross of every source's rows: power-law hot
# experts, or owners without routes) the hot owners' NICs are oversubscribed,
# the RoCE switch ECN-marks them and DCQCN cuts the senders' QP rates, which
# recover slowly: at EP8 (2 x 4 RTX Pro 5000, one 400G RoCE NIC per GPU)
# from 512 tokens per rank single calls stalled for 10-100 ms (DSv4.1 top-6
# with two owners without routes; GLM-5.3 / DSv4.1 power-law T2048 / T4096),
# with ~3M ECN-marked packets per run against 10^4..10^5 for the span
# dispatch. Up to 384 tokens per rank no chunked call stalled; 128 and 256
# gain 2-6 % from the chunks, 384 and above gain nothing or lose.
# No token upper bound for EP4/EP8/EP16: Latin-square single-FIFO chunk
# pacing (CHUNK_PACE) + equal-row chunking + dispatch-before-return
# isolation keep chunked dispatch stall-free through T=16384/32768+.
XNUMA_CHUNKS_MAX_TOKENS = {}


def select_xnuma_chunks(tokens_per_rank: int, expert_parallel_size: int, n_cross: int,
                        experts_per_rank: int) -> int:
    """Default chunk count of the chunked p2p_split dispatch (0 = off)."""
    from .transport.xnuma_layout import max_chunks

    if int(n_cross) <= 0:
        return 0
    ep = int(expert_parallel_size)
    t = int(tokens_per_rank)
    nc = int(n_cross)
    entry = XNUMA_CHUNKS.get(ep)
    if entry is not None:
        if t < entry[0]:
            return 0
        upper = XNUMA_CHUNKS_MAX_TOKENS.get(ep)
        if upper is not None and t > upper:
            return 0
        if nc >= 8:
            target = 8 if t >= 1024 else 4
        elif ep == 8:
            if t >= 4096:
                target = 16
            elif t >= 2048:
                target = 12
            else:
                target = entry[1]
        else:
            target = entry[1]
    elif nc >= 8 and t >= 16:
        # Topology-driven fallback for large multi-domain worlds (e.g. EP16
        # single-node/multi-node, EP32+): scale chunks with batch size, clamped
        # by the 128-bit landed-chunk mask and local expert count.
        target = 8 if t >= 1024 else 4
    else:
        return 0
    return min(target, max_chunks(nc, experts_per_rank))


# Flagged p2p_split records (``XnumaLayout.rflags``): the record put carries
# no commit signal; every 8 B word holds the epoch (low 32 bits) next to 4 B
# of payload and the owner polls the words it reads. Saves the strong
# signal's extra one-way latency (~8 us at EP8) on the K1 dispatch barrier's
# critical path. Default on with the chunked dispatch inside these measured
# (min, max) tokens-per-rank windows (EP sizes not listed: off). EP8 ABBA vs
# e300da3d (order new inc def def inc new, seeds 9341 / 6197, balanced +
# power-law, geomean over routes): T128 DSv4.1 -2.61 % (balanced -3.65,
# power-law -1.55), GLM-5.3 -1.96 % (-2.94 / -0.98); T256 DSv4.1 -0.53 %
# but GLM-5.3 -0.01 % (balanced +0.73 %), so T256 stays off. EP16 (chunks =
# 4, on / off ABBA, seed 9341): T64 DSv4.1 -2.3 % / GLM-5.3 -3.7 %, T128
# balanced -0.4 / -2.5 %, power-law -1.2 / -2.1 %; T16 +0.4 / -0.9 % (off).
# The span dispatch variant (record flagged, commit moved to the span put;
# EP8 T < 128 and T > 256) measured -0.1..-0.4 % geomean at EP8 T16 / T64
# (no route past -0.7 %) and stays opt-in (MEGAMOE_XNUMA_RECORD_FLAGS=1).
def select_xnuma_record_flags(
    tokens_per_rank: int,
    expert_parallel_size: int,
    chunks: int,
    *,
    n_cross: Optional[int] = None,
) -> bool:
    """Default for flagged records: chunked dispatch in small-T latency-bound regimes.

    Driven by cross-domain peer fan-out (``n_cross``) and batch size rather than
    hard-coded EP sizes: wide cross-domain fan-out (``n_cross >= 8``) benefits
    from flagged records across ``16 <= T <= 128`` (eliminating the extra commit
    signal on the K1 dispatch barrier critical path), while medium fan-out
    (``4 <= n_cross < 8``) engages on ``128 <= T <= 192``.
    """
    if not chunks:
        return False
    t = int(tokens_per_rank)
    if n_cross is not None:
        nc = int(n_cross)
        if nc >= 8:
            return 16 <= t <= 128
        if nc >= 4:
            return 64 <= t <= 192
        return False
    ep = int(expert_parallel_size)
    if ep > 8:
        return 16 <= t <= 128
    if ep >= 8:
        return 64 <= t <= 192
    return False


def select_p2p_domain(
    tokens_per_rank: int,
    expert_parallel_size: int,
    experts_per_rank: Optional[int] = None,
) -> str:
    """Default P2P domain scope for EP4/EP8 large-T prefill (env MEGAMOE_P2P_DOMAIN
    always overrides).

    On 2x4 PCIe Gen5 hosts (RTX PRO 5000 + ConnectX-8 400G NIC/GPU), intra-NUMA
    P2P saturates the 4-GPU PCIe root complex at large prefill batch sizes while
    the dedicated 400G RDMA NICs sit idle. Switching to ``self`` (all peers over
    ConnectX-8 RDMA) at EP4 T>=512 (when experts_per_rank <= 128) and EP8 T>=512
    wins strongly on both balanced and power-law routing.
    """
    env = os.environ.get("MEGAMOE_P2P_DOMAIN", "").strip().lower()
    if env:
        return env
    ep = int(expert_parallel_size)
    t = int(tokens_per_rank)
    if ep == 4 and t >= 512 and (experts_per_rank is None or int(experts_per_rank) <= 128):
        return "self"
    if ep >= 8 and t >= 512:
        return "self"
    return "numa"


def select_xnuma_compact_rec(
    tokens_per_rank: int,
    expert_parallel_size: int,
    chunks: int,
    rflags: bool,
    owner_combine: bool,
) -> bool:
    """Default for compact dispatch records (8x smaller REC_B).

    Wins on both balanced and power-law routing at T>=8192 (saves >1.3 MB/peer
    of RDMA record transfer); env MEGAMOE_XNUMA_COMPACT_REC overrides.
    """
    if not chunks or rflags or owner_combine:
        return False
    env = os.environ.get("MEGAMOE_XNUMA_COMPACT_REC", "").strip().lower()
    if env:
        return env not in ("0", "false", "off")
    ep = int(expert_parallel_size)
    min_t = 512 if ep >= 4 else 8192
    return int(tokens_per_rank) >= min_t


@dataclass(frozen=True)
class MegaMoEHeuristicInput:
    """Runtime shape, parallel decomposition, and EP-group topology."""

    tokens_per_rank: int
    hidden: int
    intermediate: int
    num_topk: int
    num_total_experts: int
    data_parallel_size: int
    tensor_parallel_size: int
    expert_parallel_size: int
    ep_same_numa_peer_count: int
    ep_cross_numa_peer_count: int
    num_sms: int
    sm_min_partition: int
    sm_partition_alignment: int
    # p2p_split: cross-NUMA peers are served through local shadow segments
    # and are therefore counted as same-NUMA peers above.
    ep_numa_split: bool = False
    # p2p_split only: GPUs per real P2P domain before folding (4 = one NUMA
    # node of a 2 x 4 host; 8 = a whole host with MEGAMOE_P2P_DOMAIN=host).
    ep_split_domain_size: int = 4

    @property
    def expected_rows_per_expert(self) -> float:
        return (
            self.tokens_per_rank
            * self.expert_parallel_size
            * self.num_topk
            / self.num_total_experts
        )

    @property
    def expected_combine_bytes_per_peer(self) -> float:
        """Uniform-route estimate of BF16 FC2 bytes returned to one peer."""

        return (
            self.tokens_per_rank
            * self.num_topk
            / self.expert_parallel_size
            * self.hidden
            * 2
        )

    @property
    def probability_one_owner_is_untouched(self) -> float:
        """Uniform-route probability that top-k selects no expert on one owner."""

        experts_per_owner = self.num_total_experts // self.expert_parallel_size
        experts_outside_owner = self.num_total_experts - experts_per_owner
        if self.num_topk > experts_outside_owner:
            return 0.0
        probability = 1.0
        for index in range(self.num_topk):
            probability *= (experts_outside_owner - index) / (
                self.num_total_experts - index
            )
        return probability

    @property
    def expected_remote_route_rows(self) -> float:
        return (
            self.tokens_per_rank
            * self.num_topk
            * (self.expert_parallel_size - 1)
            / self.expert_parallel_size
        )

    @property
    def expected_duplicate_remote_owner_rows(self) -> float:
        unique_remote_owner_rows = (
            self.tokens_per_rank
            * (self.expert_parallel_size - 1)
            * (1.0 - self.probability_one_owner_is_untouched)
        )
        return max(
            self.expected_remote_route_rows - unique_remote_owner_rows,
            0.0,
        )

    @property
    def expected_dispatch_rank_cache_saved_bytes(self) -> float:
        activation_row_bytes = self.hidden
        scale_row_bytes = (self.hidden + 31) // 32
        return self.expected_duplicate_remote_owner_rows * (
            activation_row_bytes + scale_row_bytes
        )

    @property
    def expected_dispatch_rank_cache_saved_fraction(self) -> float:
        if self.expected_remote_route_rows == 0:
            return 0.0
        return (
            self.expected_duplicate_remote_owner_rows
            / self.expected_remote_route_rows
        )

    def validate(self) -> None:
        positive = {
            "tokens_per_rank": self.tokens_per_rank,
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "num_topk": self.num_topk,
            "num_total_experts": self.num_total_experts,
            "data_parallel_size": self.data_parallel_size,
            "tensor_parallel_size": self.tensor_parallel_size,
            "expert_parallel_size": self.expert_parallel_size,
            "num_sms": self.num_sms,
            "sm_min_partition": self.sm_min_partition,
            "sm_partition_alignment": self.sm_partition_alignment,
        }
        invalid = {name: value for name, value in positive.items() if value <= 0}
        if invalid:
            raise ValueError(f"heuristic inputs must be positive, got {invalid}")
        if self.num_total_experts % self.expert_parallel_size:
            raise ValueError(
                "num_total_experts must be divisible by expert_parallel_size"
            )
        if self.num_topk > self.num_total_experts:
            raise ValueError("num_topk must not exceed num_total_experts")
        if self.ep_same_numa_peer_count < 0 or self.ep_cross_numa_peer_count < 0:
            raise ValueError("EP peer counts must be non-negative")
        if (
            self.ep_same_numa_peer_count
            + self.ep_cross_numa_peer_count
            != self.expert_parallel_size - 1
        ):
            raise ValueError(
                "same-NUMA and cross-NUMA peers must describe the complete "
                "remote EP group"
            )
        if self.num_sms < 2 * self.sm_min_partition:
            raise ValueError(
                f"{self.num_sms} SMs cannot form two Green Context "
                f"partitions of at least {self.sm_min_partition} SMs"
            )


@dataclass(frozen=True)
class MegaMoEHeuristicOverrides:
    """Benchmark-only explicit overrides; ``None`` means use the heuristic."""

    comm_backend: Optional[str] = None
    token_back_mode: Optional[str] = None
    k1_tile: Optional[Tile] = None
    k2_tile: Optional[Tile] = None
    k2_stages: Optional[int] = None
    k2_warps: Optional[int] = None
    ready_queue_bundle: Optional[int] = None
    k1_sms: Optional[int] = None
    k2_sms: Optional[int] = None
    tx_sms: Optional[int] = None
    rx_sms: Optional[int] = None
    k2_tail_reclaim: Optional[bool] = None
    dispatch_chunk_tokens: Optional[int] = None
    combine_chunk_rows: Optional[int] = None
    dispatch_channels: Optional[int] = None
    combine_channels: Optional[int] = None
    dispatch_slots: Optional[int] = None
    combine_slots: Optional[int] = None
    combine_blocking_put: Optional[bool] = None
    dispatch_local_handoff_windows: Optional[int] = None
    dispatch_remote_handoff_windows: Optional[int] = None
    ibgda_rc_per_pe: Optional[int] = None
    ibgda_rc_mapping: Optional[str] = None
    tp_k3_chunks: Optional[int] = None
    dispatch_compute_overlap: Optional[bool] = None
    dispatch_rank_cache: Optional[bool] = None
    dispatch_rank_cache_debug: Optional[bool] = None
    rank_local_combine: Optional[bool] = None
    fc1_utility_postprocess: Optional[bool] = None
    # None selects the qualified automatic overlay; "default" forces legacy.
    weight_eviction_policy: Optional[str] = None
    activation_eviction_policy: Optional[str] = None
    # Residency / pipeline knobs (None keeps the selected value).
    k1_ctas_per_sm: Optional[int] = None
    k1_stages: Optional[int] = None
    k2_launch_factor: Optional[int] = None
    weight_prefetch_ahead: Optional[int] = None
    # Push dispatch (None: on for p2p_direct up to PUSH_DISPATCH_MAX_TOKENS).
    push_dispatch: Optional[bool] = None
    # t=0 FC1 weight L2 prefetch in K tiles (None: 0 = off; see the config).
    k1_t0_prefetch: Optional[int] = None
    # K2 register allocation (None: follows the K2 tile). Pinned by tuned-table
    # anchors whose measured K2 N16 tile came from the automatic decode policy
    # (which uses natural registers) rather than an explicit tile override.
    k2_natural_regs: Optional[bool] = None
    k2_min_blocks_per_sm: Optional[int] = None
    # Generic decode preset for untabulated shapes (``generic_decode_knobs``):
    # None = on where it applies, False = off (the tuner measures table knobs
    # relative to the selection without it). Consumed by the table layer.
    generic_decode_preset: Optional[bool] = None
    # Fused single-kernel decode (B3) for p2p_split small decode (None: auto
    # T <= FUSED_SINGLE_KERNEL_MAX_TOKENS; True/False: explicit override).
    fused_single_kernel: Optional[bool] = None
    # Fused single-kernel N tile size (None: 16; 16/32/64 supported).
    fused_tile_n: Optional[int] = None


@dataclass(frozen=True)
class MegaMoEKernelConfig:
    """One fully resolved JIT/launch/transport configuration."""

    comm_backend: str
    kernel_comm_backend: str
    token_back_mode: str

    k1_tile: Tile
    k2_tile: Tile
    k2_stages: int
    k2_warps: int

    k1_sms: int
    k2_sms: int
    tx_sms: int
    rx_sms: int
    sm_min_partition: int
    sm_partition_alignment: int

    dispatch_chunk_tokens: int
    combine_chunk_rows: int
    dispatch_channels: int
    combine_channels: int
    dispatch_slots: int
    combine_slots: int
    combine_blocking_put: bool
    dispatch_local_handoff_windows: int
    dispatch_remote_handoff_windows: int
    ibgda_rc_per_pe: int
    ibgda_rc_mapping: str
    tp_k3_chunks: int

    dispatch_pull_mode: str
    dispatch_warps_per_tile: int
    dispatch_compute_overlap: bool
    dispatch_rank_cache: bool
    dispatch_rank_cache_debug: bool
    rank_local_combine: bool
    k1_ready_queue: bool
    k1_ready_queue_m_rotation: int
    k2_ready_queue: bool
    ready_queue_bundle: int
    k2_natural_regs: bool
    k2_min_blocks_per_sm: int
    k2_tail_reclaim: bool

    expected_rows_per_expert: float
    fc1_utility_postprocess: bool = False
    weight_eviction_policy: str = "default"
    activation_eviction_policy: str = "default"
    # K1 CTAs resident per K1 SM (2 = dual residency: K1 grid, scheduler and
    # producer counts double on the same physical SMs; needs 1 dispatch warp).
    k1_ctas_per_sm: int = 1
    # K1 TMA A/B pipeline depth; None keeps the kernel's own choice.
    k1_stages: Optional[int] = None
    # Multiplier on the K2 launch grid for 8-warp K2 (compiled for two CTAs
    # per SM but launched one per SM by default).
    k2_launch_factor: int = 1
    # K tiles ahead for the K1/K2 weight-producer L2 prefetch (0 = off).
    weight_prefetch_ahead: int = 0
    # Sources push the routed input rows into same-NUMA owners' local shadows
    # (p2p_direct kernel transport only; the caller allocates the shadows).
    push_dispatch: bool = False
    # t=0 FC1 weight prefetch: K1 ready-queue positions become static
    # (expert-major order of the dispatched (expert, token-tile) blocks instead
    # of publish order), and at K1 entry each K1 CTA prefetches into L2 the
    # first ``k1_t0_prefetch`` K tiles of the weight tile its first claimed
    # queue position is expected to hold (0 = off: dynamic publish order).
    k1_t0_prefetch: int = 0
    # Fused single-kernel decode (B3) on p2p_split small decode (T <= 16).
    fused_single_kernel: bool = False
    # Fused single-kernel N tile size (16/32/64; 16 default, 32 for EP16 T=32..64).
    fused_tile_n: int = 16

    def __post_init__(self):
        if self.weight_prefetch_ahead not in (0, 4, 8):
            raise ValueError("weight_prefetch_ahead must be 0, 4 or 8")
        if self.k1_ctas_per_sm not in (1, 2):
            raise ValueError("k1_ctas_per_sm must be 1 or 2")
        if self.k1_stages is not None and self.k1_stages not in (2, 3, 4, 5):
            raise ValueError("k1_stages must be 2..5 or None")
        if self.k2_launch_factor not in (1, 2):
            raise ValueError("k2_launch_factor must be 1 or 2")
        if self.fused_tile_n not in (16, 32, 64):
            raise ValueError("fused_tile_n must be 16, 32 or 64")
        if self.k2_launch_factor == 2 and self.k2_warps == 12:
            raise ValueError("k2_launch_factor=2 applies to 8-warp K2 only (12-warp K2 already runs two CTAs/SM)")
        if (self.k1_ctas_per_sm == 2 or self.k2_launch_factor == 2) and (
                self.expected_rows_per_expert > RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT
                and os.environ.get("MEGA_SPLIT_ALLOW_DUAL_RESIDENCY", "0") != "1"):
            # Two CTAs of one kernel per SM produce intermittent wrong rows at
            # higher load (dsv41 EP4 T1024: 5/20 runs; 0/16 at <= 32 rows).
            raise ValueError(
                "k1_ctas_per_sm=2 / k2_launch_factor=2 are qualified only up to "
                f"{RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT} expected rows per expert")
        if self.k2_tail_reclaim and self.kernel_comm_backend != "p2p_direct":
            # The tail-reclaim drain stays resident on the K1 partition while
            # the GIN ring TX/RX workers poll for progress: the graph
            # deadlocks (reproduced with nvshmem_hybrid at T16 .. T24576).
            raise ValueError("k2_tail_reclaim requires the p2p_direct kernel transport")
        if self.k2_launch_factor == 2 and self.k2_tile[1] > 32:
            # Two CTAs per SM must be co-resident: the persistent K2 grid
            # synchronizes in software and deadlocks if one cannot launch.
            # N64/N128 K2 tiles do not fit twice per SM.
            raise ValueError("k2_launch_factor=2 needs a K2 tile with N <= 32 (two CTAs per SM)")
        if self.activation_eviction_policy not in ("default", "evict_last"):
            raise ValueError("activation_eviction_policy must be default or evict_last")
        if self.push_dispatch and (self.kernel_comm_backend != "p2p_direct"
                                   or self.dispatch_pull_mode != "token_strided"):
            raise ValueError("push_dispatch needs the p2p_direct kernel transport and the token-strided pull")
        if self.weight_eviction_policy not in ("default", "evict_first"):
            raise ValueError("weight_eviction_policy must be default or evict_first")
        if not 0 <= self.k1_t0_prefetch <= K1_T0_PREFETCH_MAX_K_TILES:
            raise ValueError(f"k1_t0_prefetch must be 0..{K1_T0_PREFETCH_MAX_K_TILES} K tiles")
        if self.k1_t0_prefetch and (self.kernel_comm_backend != "p2p_direct"
                                    or self.dispatch_pull_mode != "token_strided"
                                    or not self.k1_ready_queue):
            raise ValueError("k1_t0_prefetch needs the p2p_direct kernel transport, the token-strided "
                             "pull and the K1 ready queue")

    @property
    def total_sms(self) -> int:
        return self.k1_sms + self.k2_sms + self.tx_sms + self.rx_sms

    def with_overrides(
        self, overrides: MegaMoEHeuristicOverrides
    ) -> "MegaMoEKernelConfig":
        if (
            overrides.ready_queue_bundle is not None
            and overrides.ready_queue_bundle <= 0
        ):
            raise ValueError("ready_queue_bundle must be positive")
        if overrides.k2_warps is not None and overrides.k2_warps not in (8, 12):
            raise ValueError("k2_warps must be 8 or 12")
        if overrides.activation_eviction_policy not in (None, "default", "evict_last"):
            raise ValueError("activation_eviction_policy must be default or evict_last")
        if overrides.weight_eviction_policy not in (None, "default", "evict_first"):
            raise ValueError("weight_eviction_policy must be default or evict_first")
        updates = {
            name: value
            for name, value in vars(overrides).items()
            # The preset switch selects table-layer defaults, not a config field.
            if value is not None and name != "generic_decode_preset"
        }
        if not updates:
            return self
        sm_names = ("k1_sms", "k2_sms", "tx_sms", "rx_sms")
        provided_sms = [name for name in sm_names if name in updates]
        if provided_sms and len(provided_sms) != len(sm_names):
            raise ValueError(
                "K1/K2/TX/RX SM overrides form one transport preset; "
                f"provide all four, got {provided_sms}"
            )

        deferred = {
            "comm_backend",
            "token_back_mode",
            *sm_names,
        }
        config = replace(
            self,
            **{name: value for name, value in updates.items() if name not in deferred},
        )
        if overrides.k2_tile is not None:
            token_n = config.k2_tile[1]
            config = replace(
                config,
                k2_stages=(
                    overrides.k2_stages
                    if overrides.k2_stages is not None
                    else (
                        3
                        if (
                            token_n == 64
                            or (
                                token_n == 128
                                and config.expected_rows_per_expert <= 512.0
                            )
                        )
                        else 2
                    )
                ),
                k2_natural_regs=(
                    overrides.k2_natural_regs
                    if overrides.k2_natural_regs is not None
                    else token_n == 32
                ),
                k2_min_blocks_per_sm=(
                    overrides.k2_min_blocks_per_sm
                    if overrides.k2_min_blocks_per_sm is not None
                    else (2 if token_n == 32 else 1)
                ),
            )

        backend = overrides.comm_backend or config.comm_backend
        if backend == "p2p_direct":
            reference = (
                _LOCAL_N64_SM_PARTITION
                if config.k2_tile[1] == 64
                else _LOCAL_DEFAULT_SM_PARTITION
            )
            if backend == self.comm_backend and config.k2_tile == self.k2_tile:
                # Unrelated overrides must preserve the workload-selected
                # partition (including the compact N64 64/46 preset).
                k1_sms, k2_sms = self.k1_sms, self.k2_sms
            else:
                k1_sms, k2_sms = _scale_sm_partition(
                    num_sms=config.total_sms,
                    reference_counts=reference,
                    min_partition=config.sm_min_partition,
                    alignment=config.sm_partition_alignment,
                )
            config = replace(
                config,
                comm_backend=backend,
                kernel_comm_backend="p2p_direct",
                token_back_mode="epi_warps",
                k1_sms=k1_sms,
                k2_sms=k2_sms,
                tx_sms=0,
                rx_sms=0,
            )
        elif backend in ("nvshmem_hybrid", "nvshmem_ibgda"):
            k1_sms, tx_sms, rx_sms, k2_sms = _scale_sm_partition(
                num_sms=config.total_sms,
                reference_counts=_HYBRID_SM_PARTITION,
                min_partition=config.sm_min_partition,
                alignment=config.sm_partition_alignment,
            )
            config = replace(
                config,
                comm_backend=backend,
                kernel_comm_backend="nvshmem_ibgda",
                token_back_mode="reuse_dispatch_warps",
                k1_sms=k1_sms,
                k2_sms=k2_sms,
                tx_sms=tx_sms,
                rx_sms=rx_sms,
            )
        else:
            raise ValueError(f"unsupported comm backend {backend!r}")

        required_token_back = (
            "epi_warps" if backend == "p2p_direct" else "reuse_dispatch_warps"
        )
        if (
            overrides.token_back_mode is not None
            and overrides.token_back_mode != required_token_back
        ):
            raise ValueError(
                f"comm backend {backend!r} requires token_back_mode "
                f"{required_token_back!r}, got {overrides.token_back_mode!r}"
            )
        if provided_sms:
            config = replace(
                config,
                **{name: updates[name] for name in sm_names},
            )
        return config


def select_legacy_config(
    shape: MegaMoEHeuristicInput,
    overrides: Optional[MegaMoEHeuristicOverrides] = None,
) -> MegaMoEKernelConfig:
    """Select exactly one SM120 configuration without autotuning."""

    shape.validate()
    rows = shape.expected_rows_per_expert
    decode_bucket = _select_decode_row_bucket(shape.tokens_per_rank)
    # DP4 decode reserves 25% admission headroom at global CC1024, producing
    # at most 320 graph rows per rank. Keep that bucket on the latency-tuned
    # N32 path instead of crossing the N64 expected-rows threshold at exactly
    # 30 rows/expert for the DSV4-flash shape.
    force_decode_n32 = (
        decode_bucket == 320
        and shape.tensor_parallel_size == 1
        and shape.expert_parallel_size == 4
        and shape.ep_cross_numa_peer_count == 0
        and rows <= 32.0
    )
    # Offline RTX Pro 5000 scan: N32 wins through 28 rows/expert, N64
    # wins from 30 through 63, and N128 wins at 64 and above.
    if force_decode_n32 or rows < 30.0:
        token_n = 32
    elif rows < 64.0:
        token_n = 64
    else:
        token_n = 128

    tile = (64, token_n, 128)
    cross_numa = shape.ep_cross_numa_peer_count > 0

    if cross_numa:
        # Unfolded cross-NUMA peers mean the GIN-ring transport. Without an
        # explicit backend it is the default only where the backend rule
        # (``tuned_table.preferred_ep8_backend``: table anchor, else
        # p2p_split up to SPLIT_RULE_MAX_TOKENS and hybrid above when the
        # driver can split the SMs for it) picks it. Where the rule picks
        # p2p_split, callers express it by folding the cross peers into the
        # same-domain count with ``ep_numa_split=True``.
        if overrides is None or overrides.comm_backend is None:
            from .tuned_table import preferred_ep8_backend

            if preferred_ep8_backend(shape) != "hybrid":
                raise ValueError(
                    "cross-NUMA EP peers without an explicit comm_backend: "
                    "this size uses p2p_split (fold the cross peers into "
                    "ep_same_numa_peer_count and set ep_numa_split=True; see "
                    "tuned_table.preferred_ep8_backend) or pass comm_backend "
                    "explicitly"
                )
        # The RTX Pro 5000 cross-NUMA scan selected 48/16/16/30. Preserve
        # those proportions on other SM120 devices and align explicit groups
        # to the device's Green Context co-schedule granularity.
        comm_backend = "nvshmem_hybrid"
        kernel_comm_backend = "nvshmem_ibgda"
        k1_sms, tx_sms, rx_sms, k2_sms = _scale_sm_partition(
            num_sms=shape.num_sms,
            reference_counts=_HYBRID_SM_PARTITION,
            min_partition=shape.sm_min_partition,
            alignment=shape.sm_partition_alignment,
        )
    else:
        comm_backend = "p2p_direct"
        kernel_comm_backend = "p2p_direct"
        # N64 needs more K1 waves on this kernel; N32/N128 are balanced by the
        # measured 72/38 split.  This depends on the selected tile, not DP.
        reference = (
            _LOCAL_N64_SM_PARTITION
            if token_n == 64
            else _LOCAL_DEFAULT_SM_PARTITION
        )
        # Medium N64 waves with compact activation/weight rows are K2-tail
        # limited. The measured 64/46 partition leaves more SMs for K2.
        # Wider rows and N128 prefill retain their previous partition.
        if (
            token_n == 64
            and shape.expert_parallel_size == 4
            and shape.tensor_parallel_size == 1
            and shape.num_sms == 110
            and shape.hidden <= 4096
            and shape.intermediate <= 4096
        ):
            reference = (64, 46)
        k1_sms, k2_sms = _scale_sm_partition(
            num_sms=shape.num_sms,
            reference_counts=reference,
            min_partition=shape.sm_min_partition,
            alignment=shape.sm_partition_alignment,
        )
        tx_sms, rx_sms = 0, 0

    # A dispatch row contains MXFP8 activations, one E8M0 scale per 32
    # elements, and FP32 top-k weights.  Keeping a cross-NUMA IBGDA operation
    # below roughly 384 KiB avoids the wide-hidden head-of-line stalls seen on
    # RTX Pro 5000.  The 512--1024-token band also benefits from a 32-row
    # first handoff even when a 64-row payload fits the byte limit; above that
    # band the extra operations outweigh the earlier first tile.
    dispatch_bytes_per_token = (
        shape.hidden
        + (shape.hidden + 31) // 32
        + shape.num_topk * 4
    )
    dispatch_chunk_tokens = (
        32
        if (
            cross_numa
            and (
                512 <= shape.tokens_per_rank <= 1024
                or (
                    shape.tokens_per_rank >= 128
                    and dispatch_bytes_per_token * 64
                    > _DISPATCH_MAX_IBGDA_CHUNK_BYTES
                )
            )
        )
        else 64
    )
    dispatch_channels = 2
    combine_channels = 2
    dispatch_slots = 2
    # The EP8 128-token shape produces roughly three combine chunks per
    # peer/channel.  Keeping only two cyclic slots makes the producer wait for
    # an in-epoch credit while its peer is still completing the reciprocal
    # channel, which can form a cross-NUMA progress cycle.  Four slots cover
    # the complete small-message window; terminal ACKs still retire the epoch
    # before the next replay can reuse it.  Larger shapes stay on the measured
    # two-slot fast path so their streaming reuse distance is unchanged.
    combine_slots = (
        4
        if cross_numa and shape.tokens_per_rank <= 128
        else 2
    )
    combine_chunk_rows = 16
    combine_blocking_put = (
        cross_numa
        and shape.expected_combine_bytes_per_peer
        >= _COMBINE_BLOCKING_PUT_BYTES_PER_PEER
        and combine_chunk_rows * shape.hidden * 2
        <= _COMBINE_BLOCKING_PUT_MAX_CHUNK_BYTES
    )
    remote_handoff_windows = 2 if cross_numa else 1
    dispatch_rank_cache = (
        not cross_numa
        and shape.expert_parallel_size == 4
        and shape.ep_same_numa_peer_count == 3
        and shape.tensor_parallel_size == 1
        and shape.expected_duplicate_remote_owner_rows
        >= _DISPATCH_RANK_CACHE_MIN_DUPLICATE_ROWS
        and shape.expected_dispatch_rank_cache_saved_bytes
        >= _DISPATCH_RANK_CACHE_MIN_SAVED_BYTES
        and shape.expected_dispatch_rank_cache_saved_fraction
        >= _DISPATCH_RANK_CACHE_MIN_SAVED_FRACTION
    )
    # The 110-SM retune moves only the validated Flash shape's crossover to
    # 4K. Other geometries keep the existing 8K numerical-contract boundary.
    combine_tuning_min_tokens = _rank_local_combine_tuning_min_tokens(
        shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts
    )
    combine_min_tokens = (
        combine_tuning_min_tokens
        if shape.num_sms == 110 and combine_tuning_min_tokens is not None
        else 8192
    )
    rank_local_combine = (
        not cross_numa
        and shape.expert_parallel_size == 4
        and shape.ep_same_numa_peer_count == 3
        and shape.tensor_parallel_size == 1
        and shape.hidden >= 4096
        and shape.tokens_per_rank >= combine_min_tokens
    )

    # Except for the bounded small-message window above, keep production on
    # the shallow two-slot fast path. Fixed peer/channel CTA ownership and
    # independent terminal credits provide forward progress without growing
    # the reuse distance of wide DSV4 rows.

    config = MegaMoEKernelConfig(
        comm_backend=comm_backend,
        kernel_comm_backend=kernel_comm_backend,
        token_back_mode=(
            "reuse_dispatch_warps" if cross_numa else "epi_warps"
        ),
        # Near half-filled N128 waves, wide FC1 rows favor finer token
        # tiling. Keep K2 N128: reducing both tiles regressed in controls.
        k1_tile=(
            (64, 64, 128)
            if (
                not cross_numa
                and shape.expert_parallel_size == 4
                and shape.tensor_parallel_size == 1
                and shape.num_sms == 110
                and shape.hidden >= 6144
                and 64.0 <= rows < 96.0
            )
            else tile
        ),
        k2_tile=tile,
        k2_stages=(
            3
            if token_n == 64 or (token_n == 128 and rows <= 512.0)
            else 2
        ),
        k2_warps=8,
        k1_sms=k1_sms,
        k2_sms=k2_sms,
        tx_sms=tx_sms,
        rx_sms=rx_sms,
        sm_min_partition=shape.sm_min_partition,
        sm_partition_alignment=shape.sm_partition_alignment,
        dispatch_chunk_tokens=dispatch_chunk_tokens,
        combine_chunk_rows=combine_chunk_rows,
        dispatch_channels=dispatch_channels,
        combine_channels=combine_channels,
        dispatch_slots=dispatch_slots,
        combine_slots=combine_slots,
        combine_blocking_put=combine_blocking_put,
        # Same-NUMA P2P hands off after one window; cross-NUMA IBGDA after
        # two. This early epoch is independent of terminal slot ACK/credit.
        dispatch_local_handoff_windows=1,
        dispatch_remote_handoff_windows=remote_handoff_windows,
        ibgda_rc_per_pe=1,
        ibgda_rc_mapping="warp",
        tp_k3_chunks=(
            8
            if shape.tensor_parallel_size == 2
            and shape.tokens_per_rank >= 8192
            else 1
        ),
        dispatch_pull_mode="token_strided",
        dispatch_warps_per_tile=8,
        dispatch_compute_overlap=shape.tokens_per_rank >= 1024,
        dispatch_rank_cache=dispatch_rank_cache,
        dispatch_rank_cache_debug=False,
        rank_local_combine=rank_local_combine,
        k1_ready_queue=True,
        # Keep the production selector independent of DP layout.  The old
        # DP-only queue rotation was an experiment, not a portable heuristic.
        k1_ready_queue_m_rotation=0,
        k2_ready_queue=True,
        # Very short expert waves need finer-grained K2 distribution; larger
        # waves amortize queue traffic with wider hidden-tile bundles.
        ready_queue_bundle=(
            4 if rows <= 128.0 else 8 if rows <= 512.0 else 16
        ),
        k2_natural_regs=(token_n == 32),
        k2_min_blocks_per_sm=2 if token_n == 32 else 1,
        # The decode-specific selector below enables tail reclaim only for the
        # validated dual-group N16 path. Other shapes keep the regular K2
        # scheduler/workspace contract.
        k2_tail_reclaim=False,
        expected_rows_per_expert=rows,
    )
    if overrides is not None:
        config = config.with_overrides(overrides)
    if (
        config.rank_local_combine
        and config.kernel_comm_backend == "p2p_direct"
        and shape.expert_parallel_size == 4
        and shape.tensor_parallel_size == 1
        and shape.num_sms == 110
        and combine_tuning_min_tokens == 4096
        and 4096 <= shape.tokens_per_rank <= 24576
        and config.k2_tile == (64, 128, 128)
        and (
            overrides is None
            or (overrides.k2_tile is None and overrides.k2_stages is None)
        )
    ):
        config = replace(config, k2_stages=3)
    if config.dispatch_rank_cache and config.kernel_comm_backend != "p2p_direct":
        if overrides is not None and overrides.dispatch_rank_cache is True:
            raise ValueError(
                "dispatch_rank_cache requires the p2p_direct backend"
            )
        config = replace(
            config,
            dispatch_rank_cache=False,
            dispatch_rank_cache_debug=False,
        )
    if config.dispatch_rank_cache_debug and not config.dispatch_rank_cache:
        raise ValueError(
            "dispatch_rank_cache_debug requires dispatch_rank_cache"
        )
    # The decode optimization is deliberately expressed in graph rows and
    # topology, not in model names. Explicit K2 overrides denote a controlled
    # benchmark and suppress the production tuning.
    explicit_k2_override = overrides is not None and any(
        value is not None
        for value in (overrides.k2_tile, overrides.k2_stages)
    )
    explicit_tail_override = (
        overrides is not None and overrides.k2_tail_reclaim is not None
    )
    decode_bundle = (
        _DECODE_SPLIT_K2_N16_BUNDLE_BY_BUCKET.get(decode_bucket)
        if _ENABLE_PRODUCTION_DECODE_N16
        else None
    )
    if (
        not explicit_k2_override
        and config.kernel_comm_backend == "p2p_direct"
        and config.k1_tile == (64, 32, 128)
        and config.k2_tile == (64, 32, 128)
        and decode_bundle is not None
    ):
        dual_group_default = (
            decode_bucket in _DUAL_N8_DEFAULT_BUCKETS
            and shape.expert_parallel_size == 4
            and shape.tensor_parallel_size == 1
            and shape.ep_same_numa_peer_count == 3
            and shape.ep_cross_numa_peer_count == 0
            and shape.hidden >= 4096
            and shape.intermediate >= 4096
        )
        use_dual_group = (
            dual_group_default
            if overrides is None or overrides.k2_warps is None
            else overrides.k2_warps == 12
        )
        config = replace(
            config,
            k2_tile=(64, 16, 128),
            k2_stages=2,
            k2_warps=12 if use_dual_group else 8,
            ready_queue_bundle=(
                overrides.ready_queue_bundle
                if overrides is not None and overrides.ready_queue_bundle is not None
                else decode_bundle
            ),
            k2_natural_regs=True,
            k2_min_blocks_per_sm=2 if use_dual_group else 1,
            k2_tail_reclaim=(
                config.k2_tail_reclaim
                if explicit_tail_override
                else use_dual_group
            ),
        )
    if config.total_sms != shape.num_sms:
        raise ValueError(
            "resolved SM partitions must cover all device SMs: "
            f"K1={config.k1_sms}, K2={config.k2_sms}, "
            f"TX={config.tx_sms}, RX={config.rx_sms}, "
            f"total={config.total_sms}, expected={shape.num_sms}"
        )
    if config.tp_k3_chunks <= 0:
        raise ValueError("tp_k3_chunks must be positive")
    rank_local_combine_forced = (
        overrides is not None and overrides.rank_local_combine is True
    )
    if (
        config.rank_local_combine
        and not rank_local_combine_forced
        and (
            config.comm_backend != "p2p_direct"
            or config.token_back_mode != "epi_warps"
            or shape.tensor_parallel_size != 1
            or config.dispatch_rank_cache_debug
            or config.k2_warps == 12
        )
    ):
        config = replace(config, rank_local_combine=False)
    if config.rank_local_combine:
        if config.comm_backend != "p2p_direct":
            raise ValueError("rank_local_combine requires p2p_direct")
        if config.token_back_mode != "epi_warps":
            raise ValueError("rank_local_combine requires epi_warps token-back")
        if shape.tensor_parallel_size != 1:
            raise ValueError("rank_local_combine is currently validated only for TP1")
        if config.dispatch_rank_cache_debug:
            raise ValueError(
                "rank_local_combine is incompatible with dispatch_rank_cache_debug"
            )
        if config.k2_warps == 12:
            raise ValueError(
                "rank_local_combine is not compatible with the 12-warp dual-N8 K2"
            )
    if config.dispatch_local_handoff_windows <= 0:
        raise ValueError("dispatch_local_handoff_windows must be positive")
    if config.dispatch_remote_handoff_windows <= 0:
        raise ValueError("dispatch_remote_handoff_windows must be positive")
    if shape.tensor_parallel_size == 1 and config.tp_k3_chunks != 1:
        raise ValueError("TP1 requires tp_k3_chunks=1")
    return config


@lru_cache(maxsize=1)
def _builtin_policy():
    # Private immutable-in-practice calibration data; never returned to callers.
    import json
    from pathlib import Path
    return json.loads(Path(__file__).with_name("model_policy.json").read_text())


def _in_calibrated_policy_scope(shape) -> bool:
    """Shapes the calibrated EP4 model policy (``model_policy.json``) covers."""
    return (
        (shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts)
        in ((4096, 4096, 6, 256), (4096, 4096, 8, 288))
        and (shape.expert_parallel_size, shape.tensor_parallel_size,
             shape.data_parallel_size, shape.ep_same_numa_peer_count,
             shape.ep_cross_numa_peer_count, shape.num_sms,
             shape.sm_min_partition, shape.sm_partition_alignment)
        == (4, 1, 1, 3, 0, 110, 8, 8)
    )


# Generic decode preset for shapes without a table (another model, SM count
# or device), applied like a table entry: knobs relative to the rule-based
# selection, explicit overrides win. It is the pattern the tuned decode
# anchors share (156-SM dsv41 EP8 T16-64, 110-SM dsv41 EP16 T128, glm53 EP16
# T64-128): three K1 pipeline stages, K2 tail reclaim, the FC1 utility
# postprocess, evict-first weight loads and a 80/30 K1/K2 split (scaled to the
# device). Dual K1 residency / K2 launch factor 2 / K1 N16, which several
# dsv41 anchors add, were slower on held-out GLM-5.3 (110 SMs, cold L2, p50):
# EP4 T16/32/64/128 legacy 836.6/932.9/958.5/1132.8 us, dual+N16 preset
# 815.1/908.3/930.1/1057.9, this preset 801.8/900.1/921.6/984.1; EP8
# p2p_split 659.5/688.1/755.7/935.9, 557.1/576.5/645.1/923.6,
# 532.5/543.7/624.6/747.5. Scope: the validated P2P topologies (EP4 in one
# NUMA node, EP8 p2p_split over two), up to GENERIC_DECODE_MAX_TOKENS tokens
# per rank and RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT expected rows per
# expert; never where a table exists for the (signature, topology, device),
# nor in the calibrated EP4 policy's scope.
GENERIC_DECODE_MAX_TOKENS = 128
GENERIC_DECODE_TOPOLOGIES = (
    "ep4_1numa",
    "ep4_4x1",
    "ep8_2numa",
    "ep8_1domain",
    "ep16_2x2numa",
    "ep16_2x1domain",
)
GENERIC_DECODE_KNOBS = dict(
    k1_stages=3, k2_tail_reclaim="on", fc1_utility_postprocess="on",
    weight_eviction_policy="evict_first",
)
GENERIC_DECODE_SM_PARTITION = (80, 30)  # K1 | K2 on 110 SMs; scaled to the device


def generic_decode_knobs(shape) -> Optional[dict]:
    """Table-format knobs of the generic decode preset for ``shape``, or None."""
    from . import tuned_table

    if not (1 <= shape.tokens_per_rank <= GENERIC_DECODE_MAX_TOKENS
            and shape.expected_rows_per_expert <= RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT
            and shape.ep_cross_numa_peer_count == 0
            and not _in_calibrated_policy_scope(shape)):
        return None
    topology = tuned_table.topology_of(shape)
    if topology not in GENERIC_DECODE_TOPOLOGIES:
        return None
    signature = (shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts)
    if os.environ.get("MEGAMOE_TUNED_TABLE", "1").strip().lower() not in ("0", "false", "off") and tuned_table.has_table(signature, topology, tuned_table.device_of(shape)):
        return None
    try:
        k1_sms, k2_sms = _scale_sm_partition(
            num_sms=shape.num_sms, reference_counts=GENERIC_DECODE_SM_PARTITION,
            min_partition=shape.sm_min_partition, alignment=shape.sm_partition_alignment)
    except ValueError:
        return None
    knobs = dict(GENERIC_DECODE_KNOBS, sms=[k1_sms, 0, 0, k2_sms])
    if topology in tuned_table._SPLIT_TOPOLOGIES:
        knobs["backend"] = "p2p_split"
    return knobs


GENERIC_PREFILL_MIN_TOKENS = 512
GENERIC_PREFILL_RLC_MIN_TOKENS = 512
GENERIC_PREFILL_REBALANCE_MIN_TOKENS = 2048
GENERIC_PREFILL_MIN_INTERMEDIATE = 2048
GENERIC_PREFILL_SM_PARTITION = (72, 38)  # K1 | K2 on 110 SMs; scaled to the device


def generic_prefill_knobs(shape) -> Optional[dict]:
    """Geometry-driven W8A8 prefill preset for untabulated ``p2p_split`` shapes.

    W8A8 FC1/FC2 weights are 2x larger than W4A8, so wide M=128 K1/K2 tiles
    (128x128 K1 + 128x64 K2, 2-stage) with K2 tail reclaim and rank-local
    combine dramatically cut weight-load bandwidth and cross-NUMA return
    traffic across split cross-NUMA topologies (EP4 4x1, EP8 2-NUMA, EP16
    2x2-NUMA / 2x1-domain) from T >= 512. Scales the 72/38 SM split to any
    device SM count at T >= 2048 (and on EP16+) and sets dispatch_warps=1 on
    EP16+.
    """
    from . import tuned_table

    if not (shape.tokens_per_rank >= GENERIC_PREFILL_MIN_TOKENS
            and getattr(shape, "ep_numa_split", False)
            and shape.ep_cross_numa_peer_count == 0
            and shape.hidden % 128 == 0
            and (shape.intermediate // 2) % 128 == 0
            and shape.intermediate >= GENERIC_PREFILL_MIN_INTERMEDIATE
            and (shape.num_total_experts // shape.expert_parallel_size) <= tuned_table.SPLIT_MAX_EXPERTS_PER_RANK):
        return None
    topology = tuned_table.topology_of(shape)
    if topology not in tuned_table._SPLIT_TOPOLOGIES:
        return None
    signature = (shape.hidden, shape.intermediate, shape.num_topk, shape.num_total_experts)
    if os.environ.get("MEGAMOE_TUNED_TABLE", "1").strip().lower() not in ("0", "false", "off") and tuned_table.has_table(
            signature, topology, tuned_table.device_of(shape)):
        return None
    knobs = dict(
        backend="p2p_split",
        k1_m=128,
        k1_n=128,
        k2_m=128,
        k2_n=64,
        k1_stages=2,
        k2_stages=2,
        k2_warps=8,
        k2_ready_queue_bundle=2,
        k2_tail_reclaim="on",
        rank_local_combine="on",
    )
    if shape.expert_parallel_size >= 16:
        knobs["dispatch_warps"] = 1
    if shape.tokens_per_rank >= GENERIC_PREFILL_REBALANCE_MIN_TOKENS or shape.expert_parallel_size >= 16:
        try:
            k1_sms, k2_sms = _scale_sm_partition(
                num_sms=shape.num_sms, reference_counts=GENERIC_PREFILL_SM_PARTITION,
                min_partition=shape.sm_min_partition, alignment=shape.sm_partition_alignment)
            knobs["sms"] = [k1_sms, 0, 0, k2_sms]
        except ValueError:
            pass
    return knobs


def _with_tuned_table(shape, overrides):
    """Fill unset overrides from the ``tuned_table.json`` anchor entry.

    Table knobs are exactly the runner flags the tuner measured on top of the
    built-in selection, so they enter as overrides (explicit ones win) and
    the normal selection path below runs unchanged. A caller-forced backend
    other than the entry's leaves the table out.
    """
    from . import tuned_table

    preset_switch = overrides.generic_decode_preset if overrides is not None else None
    if overrides is not None and preset_switch is not None:
        overrides = replace(overrides, generic_decode_preset=None)
    entry = tuned_table.lookup(shape)
    if entry is None and preset_switch is not False:
        knobs = generic_decode_knobs(shape) or generic_prefill_knobs(shape)
        if knobs is not None:
            # Applied exactly like a table anchor at this token count.
            entry = dict(tokens=shape.tokens_per_rank, knobs=knobs)
    if entry is None:
        return overrides
    table = tuned_table.overrides_for(entry["knobs"])
    user = {k: v for k, v in vars(overrides).items() if v is not None} if overrides else {}
    if "comm_backend" in user and user["comm_backend"] != table.get("comm_backend", "p2p_direct"):
        return overrides
    if not table or set(table) <= {"comm_backend", "token_back_mode"}:
        # The default won at this anchor: built-in selection stays in charge,
        # on the anchor's backend (a measured GIN-ring anchor of the 110-SM
        # EP8 tables passes its backend explicitly; it is never a rule default).
        if "comm_backend" in table and "comm_backend" not in user:
            return replace(overrides or MegaMoEHeuristicOverrides(),
                           comm_backend=table["comm_backend"],
                           token_back_mode=user.get("token_back_mode", table.get("token_back_mode")))
        return overrides
    # Knobs are changes relative to the built-in selection *at the anchor*.
    # Pin that selection's geometry so every token count mapped to the anchor
    # runs the measured configuration (the built-in tile choice changes with
    # tokens and may not combine with e.g. dual K1 residency).
    # Resolve exactly what the tuner measured: the built-in selection at the
    # anchor with the entry's knobs as overrides.
    anchor = replace(shape, tokens_per_rank=int(entry["tokens"]))
    measured, _ = _select_config_and_dispatch_base(
        anchor, MegaMoEHeuristicOverrides(**{k: v for k, v in table.items()
                                             if k not in ("weight_eviction_policy", "push_dispatch",
                                                          "k1_t0_prefetch")}))
    merged = {name: getattr(measured, name) for name in _PINNED_FROM_ANCHOR}
    merged.update(table)
    if shape.expected_rows_per_expert > RESIDENCY_DOUBLING_MAX_ROWS_PER_EXPERT:
        # The anchor may be qualified for residency doubling; this load is not.
        # Its K1 stage count was sized for two CTAs per SM only if the entry
        # doubled residency; otherwise it is the measured single-CTA value.
        doubled = merged.get("k1_ctas_per_sm") == 2 or merged.get("k2_launch_factor") == 2
        merged.update(k1_ctas_per_sm=1, k2_launch_factor=1)
        if doubled:
            merged["k1_stages"] = None
    merged.update(user)
    if (merged.get("rank_local_combine") and "rank_local_combine" not in user
            and (merged.get("k2_warps") == 12
                 or merged.get("dispatch_rank_cache_debug")
                 or merged.get("token_back_mode", "epi_warps") != "epi_warps")):
        # The anchor's owner-rank combine cannot run with a path the caller
        # forced; the caller's choice wins and the ordinary combine serves it.
        merged["rank_local_combine"] = False
    if (user.get("rank_local_combine") is True
            and "k2_warps" not in user
            and merged.get("k2_warps") == 12):
        # Caller forced rank_local_combine; drop the anchor's 12-warp dual-N8 K2.
        merged["k2_warps"] = 8
    return MegaMoEHeuristicOverrides(**merged)


_PINNED_FROM_ANCHOR = (
    "k1_tile", "k2_tile", "k2_stages", "k2_warps", "ready_queue_bundle",
    "k1_sms", "k2_sms", "tx_sms", "rx_sms", "k2_tail_reclaim", "dispatch_chunk_tokens",
    "rank_local_combine", "fc1_utility_postprocess", "k1_ctas_per_sm", "k1_stages",
    "k2_launch_factor", "weight_prefetch_ahead", "k2_natural_regs", "k2_min_blocks_per_sm",
)


def _select_config_and_dispatch_base(shape, overrides=None, *, use_tuned_defaults=True):
    """Resolve the calibrated tile, resource, dispatch and utility policy.

    The public selector caches the final result including the weight policy.
    Explicit overrides remain authoritative; callers can opt out of built-in
    calibration with use_tuned_defaults=False. No CUDA state is kept.
    """
    # Validate user overrides before merging: partial SM presets must not be
    # accidentally accepted by filling their missing fields from the profile.
    incumbent = select_legacy_config(shape, overrides)
    if not use_tuned_defaults or not (
        _in_calibrated_policy_scope(shape)
        and incumbent.comm_backend == "p2p_direct"
        and incumbent.token_back_mode == "epi_warps"
    ):
        return incumbent, None
    if not 16 <= shape.tokens_per_rank <= 24576:
        # Boundary measurements varied only utility on the legacy preset.
        # Do not extend the calibrated tile/resource/dispatch domain with it.
        base = select_legacy_config(shape)
        if overrides is not None and any(
            value is not None and value != getattr(base, key)
            for key, value in vars(overrides).items()
            if key != "fc1_utility_postprocess"
        ):
            return incumbent, None
        if overrides is not None and overrides.fc1_utility_postprocess is not None:
            return incumbent, None
        signature = [shape.hidden, shape.intermediate, shape.num_topk,
                     shape.num_total_experts]
        for row in _builtin_policy().get("fc1_postprocess", {}).get("ranges", []):
            if (row["signature"] == signature
                    and row["tokens"][0] <= shape.tokens_per_rank <= row["tokens"][1]
                    and (not row.get("requires_rank_local_combine", False)
                         or incumbent.rank_local_combine)):
                return replace(incumbent, fc1_utility_postprocess=row["utility"]), None
        return incumbent, None
    from .model_policy import select
    base = select_legacy_config(shape)
    compact = dict(k1=base.k1_tile[1], k2=base.k2_tile[1],
        stage=base.k2_stages, sm=base.k1_sms, bundle=base.ready_queue_bundle,
        warps=base.k2_warps, tail=base.k2_tail_reclaim,
        cache=base.dispatch_rank_cache, lc=base.rank_local_combine, dispatch=1)
    # The legacy dispatch rule for these two shapes; keep calibration's input
    # identical to the frozen explicit selector, including fallback regions.
    if base.expected_rows_per_expert > 192 and not (
        base.rank_local_combine and shape.num_topk == 6
    ):
        compact['dispatch'] = 4
    config, _ = select(dict(t=shape.tokens_per_rank, h=shape.hidden,
        i=shape.intermediate, k=shape.num_topk, e=shape.num_total_experts),
        _builtin_policy(), compact)
    defaults = dict(k1_tile=(64, config['k1'], 128),
        k2_tile=(64, config['k2'], 128), k2_stages=config['stage'],
        k1_sms=config['sm'], k2_sms=110-config['sm'], tx_sms=0, rx_sms=0,
        ready_queue_bundle=config['bundle'], k2_warps=config['warps'],
        k2_tail_reclaim=config['tail'], dispatch_rank_cache=config['cache'],
        rank_local_combine=config['lc'])
    # A separately qualified FC1 layer preserves the complete transport/K2
    # preset above. Its bounded ranges are measured jointly, not inferred by
    # adding the isolated N16 and utility gains. Custom resource presets do
    # not automatically inherit this layer; explicit utility overrides still
    # remain authoritative below.
    fc1_default = None
    custom_preset = overrides is not None and any(
        getattr(overrides, key) is not None
        and getattr(overrides, key) != value
        for key, value in defaults.items() if key != 'k1_tile'
    )
    if not custom_preset:
        signature = [shape.hidden, shape.intermediate, shape.num_topk,
                     shape.num_total_experts]
        for row in _builtin_policy().get('fc1_postprocess', {}).get('ranges', []):
            if (row['signature'] == signature
                    and row['tokens'][0] <= shape.tokens_per_rank <= row['tokens'][1]
                    and (not row.get('requires_rank_local_combine', False)
                         or defaults['rank_local_combine'])):
                fc1_default = row
                break
    qualified_k1_tile = (
        (64, fc1_default['k1_n'], 128)
        if fc1_default is not None and 'k1_n' in fc1_default
        else defaults['k1_tile']
    )
    # Changing tile/warp geometry leaves the calibrated complete preset.
    # Retain legacy dependent defaults (e.g. disabling dual N8 disables tail).
    if overrides is not None and any(
        getattr(overrides, key) is not None
        and getattr(overrides, key) not in (
            (defaults[key], qualified_k1_tile) if key == 'k1_tile'
            else (defaults[key],)
        )
        for key in ('k1_tile', 'k2_tile', 'k2_warps')
    ):
        return incumbent, None
    if overrides is not None and overrides.dispatch_rank_cache_debug:
        return incumbent, None
    if fc1_default is not None:
        defaults.update(k1_tile=qualified_k1_tile,
                        fc1_utility_postprocess=fc1_default['utility'])
    defaults.update({k:v for k,v in vars(overrides or MegaMoEHeuristicOverrides()).items()
                     if v is not None})
    selected = select_legacy_config(shape, MegaMoEHeuristicOverrides(**defaults))
    return selected, config['dispatch']


def _select_weight_cache_policy(shape, config, *, activation=False):
    """Use only qualified shapes with the complete, unchanged launch preset.

    L2 eviction priority affects reuse across both weight streams. A useful
    small-token result does not imply that larger or custom presets benefit.
    """
    ep = shape.expert_parallel_size
    if not (
        ep in (4, 8)
        and shape.data_parallel_size == shape.tensor_parallel_size == 1
        and shape.num_sms == 110
        and shape.sm_min_partition == shape.sm_partition_alignment == 8
        and shape.ep_same_numa_peer_count == 3
        and shape.ep_cross_numa_peer_count == ep - 4
    ):
        return "default"
    signature = [shape.hidden, shape.intermediate, shape.num_topk,
                 shape.num_total_experts]
    for row in _builtin_policy().get("weight_cache", {}).get("ranges", []):
        if (row["ep"] == ep and row["signature"] == signature
                and row["tokens"][0] <= shape.tokens_per_rank <= row["tokens"][1]):
            # A cross-NUMA (GIN-ring) config is only ever an explicit opt-in;
            # compare it with that backend's built-in preset.
            reference, _ = _select_config_and_dispatch_base(
                shape,
                MegaMoEHeuristicOverrides(comm_backend=config.comm_backend,
                                          token_back_mode=config.token_back_mode)
                if shape.ep_cross_numa_peer_count > 0 else None)
            if config == reference:
                return (row.get("activation", "default") if activation else "evict_first")
            break
    return "default"


def select_fused_single_kernel(
    shape: MegaMoEHeuristicInput,
    config: MegaMoEKernelConfig,
    *,
    explicit: Optional[bool] = None,
) -> bool:
    """Whether to run the fused single-kernel decode path (B3) on p2p_split.

    Precedence:
      1. Physical eligibility (p2p_split, <=64 local experts, no rank-local
         combine, hidden/intermediate multiples of 64, >4 SMs).
      2. ``MEGAMOE_FUSED_SINGLE_KERNEL`` env override (``0``/``1``/``off``/``on``).
      3. Explicit caller / tuned-table override (``overrides.fused_single_kernel``).
      4. Measured default: ``1 <= tokens_per_rank <= FUSED_SINGLE_KERNEL_MAX_TOKENS``.
    """
    if not (
        getattr(shape, "ep_numa_split", False)
        and config.kernel_comm_backend == "p2p_direct"
        and not config.rank_local_combine
        and (shape.num_total_experts // shape.expert_parallel_size) <= 64
        and shape.num_sms > FUSED_SINGLE_KERNEL_CO_RESERVE_SMS
        and shape.hidden % 64 == 0
        and shape.intermediate % 64 == 0
    ):
        return False
    env = os.environ.get("MEGAMOE_FUSED_SINGLE_KERNEL")
    if env is not None and env.strip() != "":
        v = env.strip().lower()
        if v in ("1", "on", "true", "yes"):
            return True
        if v in ("0", "off", "false", "no"):
            return False
    if explicit is not None:
        return bool(explicit)
    return 1 <= int(shape.tokens_per_rank) <= FUSED_SINGLE_KERNEL_MAX_TOKENS


@lru_cache(maxsize=256)
def select_config_and_dispatch(shape, overrides=None, *, use_tuned_defaults=True):
    """Resolve geometry first, then independently select both TMA cache hints.

    The policy is a performance hint shared by FC1, FC2 and tail drain. It
    changes neither synchronization nor tile/transport resource selection.
    """
    table_dispatch = (_tuned_table_dispatch_warps(shape, overrides)
                      if use_tuned_defaults else None)
    if use_tuned_defaults:
        overrides = _with_tuned_table(shape, overrides)
    elif overrides is not None and overrides.generic_decode_preset is not None:
        overrides = replace(overrides, generic_decode_preset=None)
    explicit = overrides.weight_eviction_policy if overrides is not None else None
    if explicit not in (None, "default", "evict_first"):
        raise ValueError("weight_eviction_policy must be default or evict_first")
    activation_explicit = overrides.activation_eviction_policy if overrides is not None else None
    if activation_explicit not in (None, "default", "evict_last"):
        raise ValueError("activation_eviction_policy must be default or evict_last")
    push_explicit = overrides.push_dispatch if overrides is not None else None
    t0_explicit = overrides.k1_t0_prefetch if overrides is not None else None
    fused_explicit = overrides.fused_single_kernel if overrides is not None else None
    fused_n_explicit = overrides.fused_tile_n if overrides is not None else None
    geometry_overrides = (replace(overrides, weight_eviction_policy=None, activation_eviction_policy=None,
                                  push_dispatch=None, k1_t0_prefetch=None, fused_single_kernel=None,
                                  fused_tile_n=None)
                          if overrides is not None else None)
    config, dispatch = _select_config_and_dispatch_base(
        shape, geometry_overrides, use_tuned_defaults=use_tuned_defaults)
    # The cache overlay is independent of tile and transport selection.
    policy = (explicit if explicit is not None else
              _select_weight_cache_policy(shape, config) if use_tuned_defaults
              else "default")
    activation_policy = (activation_explicit if activation_explicit is not None else
        _select_weight_cache_policy(shape, config, activation=True)
        if use_tuned_defaults else "default")
    push = push_explicit if push_explicit is not None else _select_push_dispatch(shape, config)
    fused = select_fused_single_kernel(shape, config, explicit=fused_explicit)
    config = replace(config, weight_eviction_policy=policy, activation_eviction_policy=activation_policy,
                     push_dispatch=push,
                     k1_t0_prefetch=(t0_explicit if t0_explicit is not None
                                     else _select_k1_t0_prefetch(shape, config)),
                     fused_single_kernel=fused,
                     fused_tile_n=(
                         int(os.environ["MEGAMOE_FUSED_TILE_N"])
                         if os.environ.get("MEGAMOE_FUSED_TILE_N", "").strip()
                         else (int(fused_n_explicit) if fused_n_explicit is not None else 16)
                     ))
    check_launch_safety(shape, config)
    if table_dispatch is not None:
        dispatch = table_dispatch
    return config, dispatch


def _tuned_table_dispatch_warps(shape, overrides) -> Optional[int]:
    """K1 dispatch warp count of the tuned-table anchor (knob
    ``dispatch_warps``), or None. Like the other table knobs it applies only
    when the anchor's table is used (not when the caller forces another
    backend). It enters the JIT config as ``dispatch_warp_count``; an explicit
    JIT value (``MEGA_DISPATCH_WARPS``) still wins.
    """
    from . import tuned_table

    preset_switch = overrides.generic_decode_preset if overrides is not None else None
    entry = tuned_table.lookup(shape)
    if entry is None and preset_switch is not False:
        knobs = generic_decode_knobs(shape) or generic_prefill_knobs(shape)
        if knobs is not None:
            entry = dict(tokens=shape.tokens_per_rank, knobs=knobs)
    if entry is None or entry["knobs"].get("dispatch_warps") is None:
        return None
    forced = overrides.comm_backend if overrides is not None else None
    if forced is not None and forced != tuned_table.overrides_for(entry["knobs"]).get(
            "comm_backend", "p2p_direct"):
        return None
    return int(entry["knobs"]["dispatch_warps"])


def check_launch_safety(shape, config) -> None:
    """Reject resolved configurations known to hang at the first launch.

    Every table entry, heuristic default and caller override passes through
    ``select_config_and_dispatch``, so this is the single gate.

    ``k2_launch_factor=2`` with ``k2_tail_reclaim`` off never finishes its
    first launch with an 8-warp K2 N16 tile: reproduced with p2p_split at
    EP16 and EP8 T16 and with p2p_direct at EP4 T16 (DSv4.1-Flash, 2026-11);
    the same knobs with a K2 N32 tile ran at EP4/EP8 T16/T64. Likely the
    second K2 CTA per SM is not co-resident while the non-reclaim K2 tail
    waits for the whole grid; not analysed further. Rejected: every such
    combination with a K2 N16 tile, and for p2p_split (where the hang was
    first seen) every such combination.
    """
    if config.k2_launch_factor == 2 and not config.k2_tail_reclaim and (
            shape.ep_numa_split or config.k2_tile[1] == 16):
        what = "p2p_split" if shape.ep_numa_split else "a K2 N16 tile"
        raise ValueError(
            f"k2_launch_factor=2 with k2_tail_reclaim off hangs at the first launch with {what}; "
            "set k2_tail_reclaim=on or k2_launch_factor=1")
    if config.fc1_utility_postprocess and config.k1_tile[0] != 64:
        raise ValueError(
            f"fc1_utility_postprocess requires K1 M=64 (got k1_tile={config.k1_tile}); "
            "set fc1_utility_postprocess=off for M=128 tiles")


def _select_k1_t0_prefetch(shape, config) -> int:
    """Default t=0 FC1 weight prefetch: where push dispatch is the default
    (decode, p2p_direct with same-domain peers), on one host, with the K1
    ready queue."""
    return (K1_T0_PREFETCH_DEFAULT_K_TILES if (
        _select_push_dispatch(shape, config)
        and config.k1_ready_queue
        and shape.expert_parallel_size <= K1_T0_PREFETCH_MAX_EP
    ) else 0)


def _select_push_dispatch(shape, config) -> bool:
    """Default push dispatch: decode-size p2p_direct worlds with peers."""
    return bool(
        config.kernel_comm_backend == "p2p_direct"
        and config.dispatch_pull_mode == "token_strided"
        and shape.expert_parallel_size > 1
        and shape.ep_same_numa_peer_count > 0
        and shape.tokens_per_rank <= PUSH_DISPATCH_MAX_TOKENS
    )


def select_mainloop_opt(expert_parallel_size: int, config: "MegaMoEKernelConfig",
                        ep_numa_split: bool = False,
                        tokens_per_rank: Optional[int] = None) -> int:
    """Default ``Sm120JitConfig.mainloop_opt`` for a resolved configuration.

    ``PREFILL_MAINLOOP_OPT`` when the K1 or the K2 token tile is N128 (each
    bit applies only to the N128 kernel(s)) on a p2p_direct-kernel world of
    at most ``PREFILL_MAINLOOP_OPT_MAX_EP`` ranks (one P2P domain) or a
    p2p_split world (``ep_numa_split``) of at most
    ``PREFILL_MAINLOOP_OPT_SPLIT_MAX_EP`` ranks, with one K1 CTA per SM
    (the K1 dual-N64 groups need the whole SM). Decode calls
    (``tokens_per_rank`` up to ``DECODE_MAINLOOP_OPT_MAX_TOKENS``, no N128
    tile, K1 ready queue) on a p2p_direct world of at most
    ``DECODE_MAINLOOP_OPT_MAX_EP`` ranks take ``DECODE_MAINLOOP_OPT`` (the
    expert-grouped K1 publish). Otherwise 0, the original code of every
    decode-size (N16/N32/N64) kernel.
    """
    max_ep = PREFILL_MAINLOOP_OPT_SPLIT_MAX_EP if ep_numa_split else PREFILL_MAINLOOP_OPT_MAX_EP
    p2p_direct = (config.comm_backend == "p2p_direct"
                  and config.kernel_comm_backend == "p2p_direct")
    if (p2p_direct
            and expert_parallel_size <= max_ep
            and config.k1_ctas_per_sm == 1
            and 128 in (config.k1_tile[0], config.k2_tile[0], config.k1_tile[1], config.k2_tile[1])):
        return PREFILL_MAINLOOP_OPT
    if (p2p_direct
            and not ep_numa_split
            and tokens_per_rank is not None
            and 1 <= tokens_per_rank <= DECODE_MAINLOOP_OPT_MAX_TOKENS
            and expert_parallel_size <= DECODE_MAINLOOP_OPT_MAX_EP
            and config.k1_ready_queue
            and 128 not in (config.k1_tile[1], config.k2_tile[1])):
        return DECODE_MAINLOOP_OPT
    if (p2p_direct
            and ep_numa_split
            and tokens_per_rank is not None
            and expert_parallel_size <= DECODE_MAINLOOP_OPT_SPLIT_MAX_EP
            and config.k1_ready_queue
            and config.k2_warps != 12
            and 128 not in (config.k1_tile[1], config.k2_tile[1])):
        if DECODE_STAGED_STORE_SPLIT_MIN_TOKENS <= tokens_per_rank <= DECODE_MAINLOOP_OPT_SPLIT_MAX_TOKENS:
            return DECODE_MAINLOOP_OPT_STAGED_ADEEP
        if DECODE_MAINLOOP_OPT_SPLIT_MIN_TOKENS <= tokens_per_rank < DECODE_STAGED_STORE_SPLIT_MIN_TOKENS:
            return DECODE_MAINLOOP_OPT_STAGED_ADEEP if expert_parallel_size >= 16 else DECODE_MAINLOOP_OPT
    return 0


XNUMA_EARLY_FORWARDER_SMALL_DECODE_MAX_TOKENS = 8
XNUMA_EARLY_FORWARDER_DECODE_MIN_TOKENS = 32
XNUMA_EARLY_FORWARDER_DECODE_MIN_K2_SMS = 46


def select_xnuma_early_forwarder(
    config: "MegaMoEKernelConfig",
    tokens_per_rank: Optional[int] = None,
    n_cross: Optional[int] = None,
) -> bool:
    """p2p_split: fork the cross-NUMA forwarder at graph start on K2's Green
    Context (co-resident with the K2 workers) instead of after K1 retired.

    Enabled with K2 tail reclaim for N128 (prefill) tiles, for small decode
    (<= 8 tokens/rank, paired with fsplit=1..2) when K2 has
    k2_sms >= 46, and for larger decode (>= 32 tokens/rank) when K2 has enough
    capacity (k2_sms >= 46 and k2_launch_factor >= 2) to absorb the co-resident
    forwarder CTAs without leaving a K2 drain tail.
    """
    if not (
        config.comm_backend == "p2p_direct"
        and config.kernel_comm_backend == "p2p_direct"
        and bool(config.k2_tail_reclaim)
    ):
        return False
    is_large_tile = 128 in (
        config.k1_tile[0],
        config.k2_tile[0],
        config.k1_tile[1],
        config.k2_tile[1],
    )
    # At EP16+ (n_cross >= 8, e.g. 12 cross-NUMA peers -> 12..24 forwarder CTAs),
    # co-scheduling spinning forwarders on K2's Green Context starves K2 workers.
    # For EP8 pxb/self (n_cross = 6..7) with M=128/N=128 prefill tiles, early
    # forwarder pairs with pack_fwd_sm (reserving ceil(n_cross * fsplit / 3) SMs)
    # to avoid K2 starvation and win on both balanced and power-law routes.
    is_prefill_rlc = bool(is_large_tile and config.rank_local_combine)
    if n_cross is not None:
        nc = int(n_cross)
        if is_prefill_rlc:
            # Co-resident packed forwarders reserve ceil(nc / 3) SMs (3 CTAs/SM);
            # allow whenever the reservation fits within a modest share of K2 SMs.
            fwd_sms = (nc + 2) // 3
            if fwd_sms > max(6, int(config.k2_sms) // 3):
                return False
        elif nc > (7 if is_large_tile else 4):
            return False
    if is_large_tile:
        return True
    if (
        tokens_per_rank is not None
        and tokens_per_rank <= XNUMA_EARLY_FORWARDER_SMALL_DECODE_MAX_TOKENS
    ):
        return config.k2_sms >= XNUMA_EARLY_FORWARDER_DECODE_MIN_K2_SMS
    return (
        config.k2_sms >= XNUMA_EARLY_FORWARDER_DECODE_MIN_K2_SMS
        and config.k2_launch_factor >= 2
        and (tokens_per_rank is None or tokens_per_rank >= XNUMA_EARLY_FORWARDER_DECODE_MIN_TOKENS)
    )


def select_megamoe_config(shape, overrides=None, *, use_tuned_defaults=True):
    """Select built-in defaults with explicit overrides and legacy fallback."""
    return select_config_and_dispatch(shape, overrides,
        use_tuned_defaults=use_tuned_defaults)[0]


__all__ = [
    "check_launch_safety",
    "K1_T0_PREFETCH_DEFAULT_K_TILES",
    "K1_T0_PREFETCH_MAX_K_TILES",
    "XNUMA_PACK_MIN_TOKENS",
    "select_xnuma_owner_combine",
    "select_xnuma_pack",
    "XNUMA_CHUNKS",
    "XNUMA_CHUNKS_MAX_TOKENS",
    "select_p2p_domain",
    "select_xnuma_chunks",
    "select_xnuma_compact_rec",
    "MegaMoEHeuristicInput",
    "MegaMoEHeuristicOverrides",
    "MegaMoEKernelConfig",
    "select_mainloop_opt",
    "select_xnuma_early_forwarder",
    "select_megamoe_config",
]
